## Actual OpenCL normalization against independent FP64 scalar references.
import std/[math,os,json]
import nimml/core/tensor
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc values(t: Tensor): seq[float64] =
  let c=t.contiguous
  result=newSeq[float64](c.numel)
  for i in 0..<result.len: result[i]=float64(c.basePtr[i])

proc fixture(shape: openArray[int]; salt=0): Tensor =
  result=empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i]=float32((i*7+salt) mod 29-14)/16'f32

proc check(t: Tensor; expected: seq[float64]; atol=3e-5; rtol=3e-4) =
  let actual=values(t)
  doAssert actual.len==expected.len
  for i in 0..<actual.len:
    doAssert classify(actual[i]) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(actual[i]-expected[i])<=atol+rtol*abs(expected[i]),
      "coefficient " & $i & ": " & $actual[i] & " vs " & $expected[i]

proc exact(a,b: Tensor) =
  doAssert a.shape==b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i])==cast[uint32](bc.basePtr[i])

type Reference = object
  output,dx,ds,db: seq[float64]

proc oracle(x,s,b,g: seq[float64]; rms: bool; eps: float64): Reference =
  let width=s.len
  let rows=x.len div width
  result.output=newSeq[float64](x.len)
  result.dx=newSeq[float64](x.len)
  result.ds=newSeq[float64](width)
  if not rms: result.db=newSeq[float64](width)
  for row in 0..<rows:
    let base=row*width
    var mean,varSum: float64
    if not rms:
      for j in 0..<width: mean+=x[base+j]
      mean/=float64(width)
    for j in 0..<width:
      let delta=x[base+j]-mean
      varSum+=delta*delta
    let iv=1.0/sqrt(varSum/float64(width)+eps)
    var sumH,sumHZ: float64
    for j in 0..<width:
      let i=base+j
      let z=(x[i]-mean)*iv
      result.output[i]=z*s[j]+(if rms: 0.0 else: b[j])
      let h=g[i]*s[j]
      sumH+=h
      sumHZ+=h*z
      result.ds[j]+=g[i]*z
      if not rms: result.db[j]+=g[i]
    for j in 0..<width:
      let i=base+j
      let h=g[i]*s[j]
      let z=(x[i]-mean)*iv
      result.dx[i]=iv*(h-(if rms: 0.0 else: sumH/float64(width))-z*sumHZ/float64(width))

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var cases=0

proc qualify(x: Tensor; rms: bool; eps=1e-5'f32; scaledDx=false) =
  let width=x.shape[^1]
  let s=fixture([width],7)
  for i in 0..<width: s.basePtr[i]+=0.8'f32
  let b=fixture([width],9)
  let g=fixture(x.shape,11)
  let refResult=oracle(values(x),values(s),values(b),values(g),rms,float64(eps))
  let xd=toDevice(ctx,x)
  let sd=toDevice(ctx,s)
  let bd=toDevice(ctx,b)
  let gd=toDevice(ctx,g)
  var outp,again: OpenClTensor
  var grads: OpenClNormGrads
  try:
    resetProfile(ctx)
    outp=if rms: rmsNorm(xd,sd,eps) else: layerNorm(xd,sd,bd,eps)
    grads=if rms: rmsNormBackward(xd,sd,gd,eps) else: layerNormBackward(xd,sd,gd,eps)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.bytes==4*p.downloads.commands
    doAssert outp.shape==x.shape and grads.input.shape==x.shape and grads.scale.shape == @[width]
    check(toCpu(outp),refResult.output)
    var dxAtol=3e-5
    if scaledDx:
      var magnitude=0.0
      for v in refResult.dx: magnitude=max(magnitude,abs(v))
      dxAtol=3e-5*magnitude
    check(toCpu(grads.input),refResult.dx,atol=dxAtol)
    check(toCpu(grads.scale),refResult.ds)
    if rms: doAssert grads.bias==nil
    else:
      doAssert grads.bias.shape == @[width]
      check(toCpu(grads.bias),refResult.db)
    again=if rms: rmsNorm(xd,sd,eps) else: layerNorm(xd,sd,bd,eps)
    exact(toCpu(outp),toCpu(again))
    exact(toCpu(xd),x); exact(toCpu(sd),s); exact(toCpu(bd),b); exact(toCpu(gd),g)
  finally:
    close(grads)
    for t in [outp,again,xd,sd,bd,gd]: close(t)
  doAssert deviceBytes(ctx)==0
  inc cases

try:
  for cacheOn in [false,true]:
    setBufferCacheLimit(ctx,if cacheOn: 1024*1024 else: 0)
    for rms in [false,true]:
      for dims in [@[1,1],@[3,7],@[2,3,5],@[2,255],@[2,256],@[2,257],@[2,513],@[0,7],@[2,0,5]]:
        qualify(fixture(dims,3),rms,if dims[^1]==1: 0.25'f32 else: 1e-5'f32)
      qualify(fixture([3,9],2).slice(1,1,8),rms)
      qualify(zeros([2,7]),rms)
      qualify(full([2,7],1e20'f32),rms)
      let large=fixture([2,7],6)
      for i in 0..<large.numel: large.basePtr[i]*=1e30'f32
      qualify(large,rms,scaledDx=true)
      let tiny=fixture([2,7],4)
      for i in 0..<tiny.numel: tiny.basePtr[i]*=1e-20'f32
      qualify(tiny,rms,eps=1e-20'f32,scaledDx=true)
      if not rms:
        let shifted=fixture([2,7],1)
        for i in 0..<shifted.numel: shifted.basePtr[i]=1e20'f32+shifted.basePtr[i]*1e14'f32
        qualify(shifted,rms,scaledDx=true)
    if cacheOn: doAssert bufferCacheSnapshot(ctx).reuses>0
    trimBufferCache(ctx)
    doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  setBufferCacheLimit(ctx,0)

  block finiteDifferences:
    # The FP64 oracle is checked against central finite differences of the
    # actual independent objective, then the native VJP against that oracle.
    for rms in [false,true]:
      let x=values(fixture([2,5],1))
      let s=values(fixture([5],4))
      let b=values(fixture([5],6))
      let g=values(fixture([2,5],7))
      let reference=oracle(x,s,b,g,rms,1e-3)
      proc objective(xx,ss,bb: seq[float64]): float64 =
        for i,v in oracle(xx,ss,bb,g,rms,1e-3).output: result+=v*g[i]
      for variable in 0..(if rms: 1 else: 2):
        let length=if variable==0: x.len else: s.len
        for index in 0..<length:
          var xx=values(fixture([2,5],1))
          var ss=values(fixture([5],4))
          var bb=values(fixture([5],6))
          const h=1e-5
          if variable==0: xx[index]+=h
          elif variable==1: ss[index]+=h
          else: bb[index]+=h
          let hi=objective(xx,ss,bb)
          if variable==0: xx[index]-=2*h
          elif variable==1: ss[index]-=2*h
          else: bb[index]-=2*h
          let lo=objective(xx,ss,bb)
          let expected=if variable==0: reference.dx[index]
                       elif variable==1: reference.ds[index] else: reference.db[index]
          doAssert abs((hi-lo)/(2*h)-expected)<1e-7
      let xd=toDevice(ctx,fixture([2,5],1))
      let sd=toDevice(ctx,fixture([5],4))
      let gd=toDevice(ctx,fixture([2,5],7))
      let actual=if rms: rmsNormBackward(xd,sd,gd,1e-3'f32)
                 else: layerNormBackward(xd,sd,gd,1e-3'f32)
      check(toCpu(actual.input),reference.dx)
      check(toCpu(actual.scale),reference.ds)
      if not rms: check(toCpu(actual.bias),reference.db)
      close(actual); close(xd); close(sd); close(gd)
      inc cases

  block affineTraining:
    # Manual SGD composition; no implicit reduction of parameter gradients.
    for rms in [false,true]:
      let host=fixture([3,2,5],2)
      let target=full(host.shape,0.2'f32)
      let x=toDevice(ctx,host)
      let t=toDevice(ctx,target)
      var scale=toDevice(ctx,ones([5]))
      var bias=toDevice(ctx,zeros([5]))
      var sr=values(ones([5]))
      var br=values(zeros([5]))
      let xr=values(host)
      let tr=values(target)
      try:
        for step in 0..<12:
          let y=if rms: rmsNorm(x,scale) else: layerNorm(x,scale,bias)
          let loss=mseLoss(y,t)
          let dy=mseGradient(y,t)
          let grad=if rms: rmsNormBackward(x,scale,dy)
                   else: layerNormBackward(x,scale,dy)
          let expectedY=oracle(xr,sr,br,newSeq[float64](xr.len),rms,1e-5).output
          var expectedLoss=0.0
          var gr=newSeq[float64](xr.len)
          for i,v in expectedY:
            let delta=v-tr[i]
            expectedLoss+=delta*delta/float64(xr.len)
            gr[i]=2*delta/float64(xr.len)
          check(toCpu(loss),@[expectedLoss])
          let refGrad=oracle(xr,sr,br,gr,rms,1e-5)
          check(toCpu(grad.input),refGrad.dx)
          check(toCpu(grad.scale),refGrad.ds)
          let rate=if step<6: 0.03'f32 else: 0.01'f32
          let ns=sgdCandidate(scale,grad.scale,rate)
          if not rms:
            check(toCpu(grad.bias),refGrad.db)
            let nb=sgdCandidate(bias,grad.bias,rate)
            doAssert allFiniteGroup([ns,nb])
            close(bias); bias=nb
          else: doAssert allFinite(ns)
          close(scale); scale=ns
          for j in 0..<sr.len:
            sr[j]-=float64(rate)*refGrad.ds[j]
            if not rms: br[j]-=float64(rate)*refGrad.db[j]
          check(toCpu(scale),sr)
          if not rms: check(toCpu(bias),br)
          close(grad); close(dy); close(loss); close(y)
      finally:
        close(scale); close(bias); close(x); close(t)
      inc cases

  block invalidGeometryAndValues:
    let x=toDevice(ctx,fixture([2,3],0))
    let s=toDevice(ctx,ones([3]))
    let b=toDevice(ctx,zeros([3]))
    let g=toDevice(ctx,ones([2,3]))
    let wrong=toDevice(ctx,ones([2]))
    let rank1=toDevice(ctx,ones([3]))
    let rank4=toDevice(ctx,ones([1,1,2,3]))
    let noFeatures=toDevice(ctx,zeros([2,0]))
    let other=newOpenClContext(deviceKind=kind)
    let foreign=toDevice(other,ones([3]))
    let used=deviceBytes(ctx)
    for eps in [0'f32,-1'f32,NaN.float32,Inf.float32]:
      rejected: discard rmsNorm(x,s,eps)
      rejected: discard layerNormBackward(x,s,g,eps)
    rejected: discard rmsNorm(x,wrong)
    rejected: discard rmsNorm(rank1,s)
    rejected: discard rmsNorm(rank4,s)
    rejected: discard rmsNorm(noFeatures,s)
    rejected: discard layerNorm(x,s,wrong)
    rejected: discard layerNorm(x,s,nil)
    rejected: discard rmsNorm(x,foreign)
    rejected: discard rmsNormBackward(x,s,wrong)
    rejected: discard rmsNorm(nil,s)
    for bad in [NaN.float32,Inf.float32,NegInf.float32]:
      let bx=toDevice(ctx,full([2,3],bad))
      let bs=toDevice(ctx,full([3],bad))
      rejected: discard layerNorm(bx,s,b)
      rejected: discard layerNorm(x,bs,b)
      rejected: discard layerNorm(x,s,bs)
      rejected: discard rmsNormBackward(x,s,bx)
      rejected: discard rmsNormBackward(bx,s,g)
      close(bx); close(bs)
    doAssert deviceBytes(ctx)==used
    close(foreign); close(other)
    for t in [x,s,b,g,wrong,rank1,rank4,noFeatures]: close(t)
    rejected: discard rmsNorm(x,s)
    doAssert deviceBytes(ctx)==0
    inc cases

  block numericalOverflow:
    let x=toDevice(ctx,fixture([2,3],1))
    let s=toDevice(ctx,full([3],3e38'f32))
    let b=toDevice(ctx,full([3],3e38'f32))
    let g=toDevice(ctx,full([2,3],3e38'f32))
    let used=deviceBytes(ctx)
    for rms in [false,true]:
      var failed=false
      try:
        let grad=if rms: rmsNormBackward(x,s,g) else: layerNormBackward(x,s,g)
        close(grad)
      except OpenClNumericalError: failed=true
      doAssert failed and deviceBytes(ctx)==used
    var failed=false
    try: close(layerNorm(x,s,b))
    except OpenClNumericalError: failed=true
    doAssert failed and deviceBytes(ctx)==used
    for t in [x,s,b,g]: close(t)
    inc cases

  block memoryRollback:
    # Measure the actual peak of a successful backward call, then force an
    # allocation failure with an additional 4-byte live ballast.
    let host=fixture([2,5],4)
    let gamma=ones([5])
    let upstream=fixture([2,5],8)
    let x=toDevice(ctx,host)
    let s=toDevice(ctx,gamma)
    let g=toDevice(ctx,upstream)
    resetProfile(ctx)
    let grad=layerNormBackward(x,s,g)
    let peak=int(profileSnapshot(ctx).peakBytes)
    close(grad); close(x); close(s); close(g)
    let small=newOpenClContext(deviceKind=kind,memoryLimit=peak)
    try:
      let xx=toDevice(small,host)
      let ss=toDevice(small,gamma)
      let gg=toDevice(small,upstream)
      let ballast=toDevice(small,ones([1]))
      let before=deviceBytes(small)
      var failed=false
      try: close(layerNormBackward(xx,ss,gg))
      except OpenClMemoryError: failed=true
      doAssert failed and deviceBytes(small)==before
      exact(toCpu(xx),host); exact(toCpu(ss),gamma); exact(toCpu(gg),upstream)
      close(ballast)
      let recovered=layerNormBackward(xx,ss,gg)
      let expected=oracle(values(host),values(gamma),values(zeros([5])),values(upstream),false,1e-5)
      check(toCpu(recovered.input),expected.dx)
      close(recovered); close(xx); close(ss); close(gg)
      doAssert deviceBytes(small)==0
    finally: close(small)
    inc cases

  doAssert deviceBytes(ctx)==0 and bufferCacheSnapshot(ctx).reservedBytes==0
  let report = %*{"schema":"nimml-opencl-normalization/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "fp64_forward_and_vjp":true,"finite_difference_oracle":true,
    "cache_on_off":true,"manual_sgd_steps_per_kind":12,
    "outstanding_device_bytes":deviceBytes(ctx)}
  let path=getEnv("NIMML_OPENCL_NORM_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL normalization: ",cases," groups; hardware GPU: ",info.isGpu
finally: close(ctx)
