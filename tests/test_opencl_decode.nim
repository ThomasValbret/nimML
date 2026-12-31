## Actual OpenCL RoPE and fixed-capacity KV cache qualification.
import std/[math,os,json]
import nimml/core/tensor
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc fixture(shape: openArray[int]; salt=0): Tensor =
  result=empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i]=float32((i*7+salt) mod 29-14)/16'f32

proc exact(a,b: Tensor) =
  doAssert a.shape==b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i])==cast[uint32](bc.basePtr[i]), $i

proc closeEnough(a,b: Tensor; atol=3e-6) =
  doAssert a.shape==b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    let x=float64(ac.basePtr[i])
    let y=float64(bc.basePtr[i])
    doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(x-y)<=atol*(1.0+abs(y)), $i & ": " & $x & " vs " & $y

proc ropeReference(x: Tensor; rd,offset: int; layout: OpenClRopeLayout;
                   inverse=false; base=10000.0): Tensor =
  let host=x.contiguous
  result=empty(x.shape)
  let d=x.shape[3]
  let tokens=x.shape[2]
  for row in 0..<(x.numel div d):
    let start=row*d
    for f in rd..<d: result.basePtr[start+f]=host.basePtr[start+f]
    for j in 0..<rd div 2:
      let a=if layout==oclRopeAdjacent: 2*j else: j
      let b=if layout==oclRopeAdjacent: 2*j+1 else: j+rd div 2
      let angle=float64(offset+row mod tokens)/pow(base,2.0*float64(j)/float64(rd))
      let c=cos(angle)
      let s=if inverse: -sin(angle) else: sin(angle)
      let u=float64(host.basePtr[start+a])
      let v=float64(host.basePtr[start+b])
      result.basePtr[start+a]=float32(u*c-v*s)
      result.basePtr[start+b]=float32(u*s+v*c)

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var cases=0
let decodeCounts=newJArray()

proc testRope(layout: OpenClRopeLayout; rd,positions,offset: int; x: Tensor) =
  let r=newOpenClRope(ctx,rd,positions,layout=layout)
  let xd=toDevice(ctx,x)
  let g=fixture(x.shape,19)
  let gd=toDevice(ctx,g)
  var y,dx,roundtrip: OpenClTensor
  try:
    resetProfile(ctx)
    y=rotaryEmbedding(xd,r,offset)
    dx=rotaryEmbeddingBackward(gd,r,offset)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.bytes==4*p.downloads.commands
    closeEnough(toCpu(y),ropeReference(x,rd,offset,layout))
    closeEnough(toCpu(dx),ropeReference(g,rd,offset,layout,true))
    roundtrip=rotaryEmbeddingBackward(y,r,offset)
    closeEnough(toCpu(roundtrip),x)
    let yh=toCpu(y)
    let dxh=toCpu(dx)
    let xc=x.contiguous
    var left,right: float64
    for i in 0..<x.numel:
      left+=float64(yh.basePtr[i])*float64(g.basePtr[i])
      right+=float64(xc.basePtr[i])*float64(dxh.basePtr[i])
      if i mod x.shape[3]>=rd:
        doAssert cast[uint32](yh.basePtr[i])==cast[uint32](xc.basePtr[i])
    doAssert abs(left-right)<=1e-5*(1+abs(left)+abs(right))
    exact(toCpu(xd),x); exact(toCpu(gd),g)
  finally:
    for t in [y,dx,roundtrip,xd,gd]: close(t)
    close(r)
  doAssert deviceBytes(ctx)==0
  inc cases

proc testChunks(layout: OpenClRopeLayout; batch,hq,hkv,capacity,d: int;
                chunks: seq[int]; cacheOn: bool) =
  var tokens=0
  for t in chunks: tokens+=t
  let qs = @[batch,hq,tokens,d]
  let ks = @[batch,hkv,tokens,d]
  let q=fixture(qs,1)
  let k=fixture(ks,5)
  let v=fixture(ks,9)
  let r=newOpenClRope(ctx,4,capacity,layout=layout)
  resetProfile(ctx)
  let c=newOpenClKvCache(ctx,batch,hkv,capacity,d)
  let creation=profileSnapshot(ctx)
  doAssert creation.uploads.commands==0 and creation.downloads.commands==0
  doAssert creation.kernels.commands==0
  doAssert creation.allocations==2 and creation.allocatedBytes==uint64(8*batch*hkv*capacity*d)
  doAssert kvLength(c)==0 and kvCapacity(c)==capacity
  let qd=toDevice(ctx,q)
  let kd=toDevice(ctx,k)
  let vd=toDevice(ctx,v)
  let qr=rotaryEmbedding(qd,r)
  let kr=rotaryEmbedding(kd,r)
  let full=scaledDotProductAttention(qr,kr,vd,true)
  let fullHost=toCpu(full)
  let keyHost=toCpu(kr)
  var offset=0
  var singleAlloc:uint64
  try:
    let emptyPrefix=kvCacheSnapshot(c)
    doAssert emptyPrefix.key.shape == @[batch,hkv,0,d]
    doAssert emptyPrefix.value.shape == @[batch,hkv,0,d]
    close(emptyPrefix.key); close(emptyPrefix.value)
    for length in chunks:
      let xq=toDevice(ctx,q.slice(2,offset,offset+length))
      let xk=toDevice(ctx,k.slice(2,offset,offset+length))
      let xv=toDevice(ctx,v.slice(2,offset,offset+length))
      let rq=rotaryEmbedding(xq,r,offset)
      let rk=rotaryEmbedding(xk,r,offset)
      let baseline=deviceBytes(ctx)
      resetProfile(ctx)
      let y=appendAndAttend(c,rq,rk,xv)
      let p=profileSnapshot(ctx)
      doAssert kvLength(c)==offset+length
      doAssert p.timingsComplete and p.uploads.commands==0
      doAssert p.downloads.commands==2 and p.downloads.bytes==8
      doAssert p.kernels.commands==7 and p.allocations==6
      doAssert p.liveBytes==uint64(baseline+4*rq.numel)
      if length==1:
        if singleAlloc==0: singleAlloc=p.allocatedBytes
        else: doAssert singleAlloc==p.allocatedBytes
        decodeCounts.add(%*{"batch":batch,"query_heads":hq,"kv_heads":hkv,
          "capacity":capacity,"prefix":offset+1,"cache_on":cacheOn,
          "commands":p.kernels.commands,"scalar_bytes":p.downloads.bytes,
          "uploads":p.uploads.commands,"allocated_bytes":p.allocatedBytes})
      exact(toCpu(y),fullHost.slice(2,offset,offset+length))
      offset+=length
      let prefix=kvCacheSnapshot(c)
      exact(toCpu(prefix.key),keyHost.slice(2,0,offset))
      exact(toCpu(prefix.value),v.slice(2,0,offset))
      close(prefix.key); close(prefix.value)
      for t in [xq,xk,xv,rq,rk,y]: close(t)
    let detached=kvCacheSnapshot(c)
    resetKvCache(c)
    doAssert kvLength(c)==0
    let again=appendAndAttend(c,qr,kr,vd)
    exact(toCpu(again),fullHost)
    exact(toCpu(detached.key),keyHost)
    exact(toCpu(detached.value),v)
    close(again); close(detached.key); close(detached.value)
  finally:
    for t in [qd,kd,vd,qr,kr,full]: close(t)
    close(c); close(r)
  doAssert deviceBytes(ctx)==0
  inc cases

try:
  for cacheOn in [false,true]:
    setBufferCacheLimit(ctx,if cacheOn: 2*1024*1024 else: 0)
    for layout in [oclRopeAdjacent,oclRopeRotateHalf]:
      testRope(layout,4,16,3,fixture([2,3,5,7],1))
      testRope(layout,6,16,0,fixture([1,2,4,6],3))
      testRope(layout,2,8,7,fixture([1,1,1,3],4))
      testRope(layout,4,16,16,zeros([2,3,0,7]))
      testRope(layout,4,16,3,zeros([0,2,2,6]))
      testRope(layout,4,16,5,fixture([2,3,4,9],7).slice(3,1,8))
      testRope(layout,4,65536,65530,fixture([1,2,4,5],9))
      testChunks(layout,2,4,2,11,7,@[3,1,2,1],cacheOn)
      testChunks(layout,1,3,1,7,5,@[1,1,1,1,1,1,1],cacheOn)
      testChunks(layout,1,2,2,7,6,@[7],cacheOn)
    if cacheOn: doAssert bufferCacheSnapshot(ctx).reuses>0
    trimBufferCache(ctx)
    doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  setBufferCacheLimit(ctx,0)

  block rollbackAndIsolation:
    let c=newOpenClKvCache(ctx,1,1,4,2)
    let other=newOpenClKvCache(ctx,1,1,4,2)
    let q=toDevice(ctx,ones([1,2,1,2]))
    let k=toDevice(ctx,ones([1,1,1,2]))
    let v=toDevice(ctx,full([1,1,1,2],0.5'f32))
    let badq=toDevice(ctx,full([1,2,1,2],1e30'f32))
    let badk=toDevice(ctx,full([1,1,1,2],1e30'f32))
    let nonfinite=toDevice(ctx,full([1,1,1,2],NaN.float32))
    let prefixY=appendAndAttend(c,q,k,v)
    close(prefixY)
    let saved=kvCacheSnapshot(c)
    let before=deviceBytes(ctx)
    var failed=false
    try: close(appendAndAttend(c,badq,badk,v))
    except OpenClNumericalError: failed=true
    doAssert failed and kvLength(c)==1 and kvLength(other)==0
    doAssert deviceBytes(ctx)==before
    rejected: discard appendAndAttend(c,q,k,nonfinite)
    doAssert kvLength(c)==1 and deviceBytes(ctx)==before
    let after=kvCacheSnapshot(c)
    exact(toCpu(saved.key),toCpu(after.key)); exact(toCpu(saved.value),toCpu(after.value))
    close(after.key); close(after.value)
    let next=appendAndAttend(c,q,k,v)
    let fresh=appendAndAttend(other,q,k,v)
    closeEnough(toCpu(next),full([1,2,1,2],0.5'f32))
    exact(toCpu(fresh),full([1,2,1,2],0.5'f32))
    close(next); close(fresh)
    doAssert kvLength(c)==2 and kvLength(other)==1
    let q2=toDevice(ctx,ones([1,2,3,2]))
    let k2=toDevice(ctx,ones([1,1,3,2]))
    let v2=toDevice(ctx,ones([1,1,3,2]))
    rejected: discard appendAndAttend(c,q2,k2,v2)
    doAssert kvLength(c)==2
    exact(toCpu(saved.key),ones([1,1,1,2]))
    close(saved.key); close(saved.value)
    for t in [q,k,v,badq,badk,nonfinite,q2,k2,v2]: close(t)
    close(other); close(c)
    rejected: discard kvLength(c)
    doAssert deviceBytes(ctx)==0
    inc cases

  block memoryRollback:
    # Capacity buffers (80 bytes), chunk inputs (64), output (32), stats (32).
    let small=newOpenClContext(deviceKind=kind,memoryLimit=208)
    try:
      let c=newOpenClKvCache(small,1,1,5,2)
      let q=toDevice(small,ones([1,2,2,2]))
      let k=toDevice(small,ones([1,1,2,2]))
      let v=toDevice(small,full([1,1,2,2],0.25'f32))
      let ballast=toDevice(small,ones([1]))
      let before=deviceBytes(small)
      var failed=false
      try: close(appendAndAttend(c,q,k,v))
      except OpenClMemoryError: failed=true
      doAssert failed and kvLength(c)==0 and deviceBytes(small)==before
      close(ballast)
      let y=appendAndAttend(c,q,k,v)
      closeEnough(toCpu(y),full([1,2,2,2],0.25'f32))
      doAssert kvLength(c)==2
      close(y); close(q); close(k); close(v); close(c)
      doAssert deviceBytes(small)==0
    finally: close(small)
    inc cases

  block rejection:
    rejected: discard newOpenClRope(ctx,3,16)
    rejected: discard newOpenClRope(ctx,2,0)
    rejected: discard newOpenClRope(ctx,2,4,base=1.0)
    rejected: discard newOpenClRope(ctx,2,4,base=Inf)
    rejected: discard newOpenClRope(ctx,4,16,maxTableBytes=4)
    rejected: discard newOpenClKvCache(ctx,0,1,4,2)
    rejected: discard newOpenClKvCache(ctx,1,0,4,2)
    rejected: discard newOpenClKvCache(ctx,1,1,0,2)
    rejected: discard newOpenClKvCache(ctx,1,1,4,0)
    let r=newOpenClRope(ctx,4,8)
    let x=toDevice(ctx,ones([1,2,2,5]))
    let narrow=toDevice(ctx,ones([1,2,2,3]))
    let rank3=toDevice(ctx,ones([2,2,5]))
    let bad=toDevice(ctx,full([1,2,2,5],Inf.float32))
    let c=newOpenClKvCache(ctx,1,1,4,5)
    let k=toDevice(ctx,ones([1,1,2,5]))
    let different=toDevice(ctx,ones([1,1,1,5]))
    let zero=toDevice(ctx,zeros([1,1,0,5]))
    let other=newOpenClContext(deviceKind=kind)
    let foreign=toDevice(other,ones([1,1,2,5]))
    let used=deviceBytes(ctx)
    rejected: discard rotaryEmbedding(x,r,-1)
    rejected: discard rotaryEmbedding(x,r,7)
    rejected: discard rotaryEmbedding(narrow,r)
    rejected: discard rotaryEmbedding(rank3,r)
    rejected: discard rotaryEmbedding(bad,r)
    rejected: discard rotaryEmbedding(foreign,r)
    rejected: discard appendAndAttend(c,x,k,different)
    rejected: discard appendAndAttend(c,x,k,foreign)
    rejected: discard appendAndAttend(c,x,zero,zero)
    doAssert deviceBytes(ctx)==used and kvLength(c)==0
    close(r); rejected: discard rotaryEmbedding(x,r)
    close(c)
    for t in [x,narrow,rank3,bad,k,different,zero]: close(t)
    close(foreign); close(other)
    doAssert deviceBytes(ctx)==0
    inc cases

  doAssert deviceBytes(ctx)==0 and bufferCacheSnapshot(ctx).reservedBytes==0
  let report = %*{"schema":"nimml-opencl-decode/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "rope_fp64_reference":true,"chunked_vs_full_bitwise":true,
    "cache_on_off":true,"decode_counts":decodeCounts,"outstanding_device_bytes":deviceBytes(ctx)}
  let path=getEnv("NIMML_OPENCL_DECODE_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL decode: ",cases," groups; hardware GPU: ",info.isGpu
finally: close(ctx)
