## Actual OpenCL attention against independent FP64 scalar softmax/VJP.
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

proc check(t: Tensor; expected: seq[float64]; atol=4e-5; rtol=4e-4) =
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
    doAssert cast[uint32](ac.basePtr[i])==cast[uint32](bc.basePtr[i]), $i

type Reference = object
  output,dq,dk,dv: seq[float64]

proc oracle(q,k,v,g: seq[float64]; qs,ks: seq[int]; causal: bool; offset: int): Reference =
  let (batch,hq,tq,d)=(qs[0],qs[1],qs[2],qs[3])
  let hkv=ks[1]
  let tk=ks[2]
  let scale=1.0/sqrt(float64(d))
  result.output=newSeq[float64](q.len)
  result.dq=newSeq[float64](q.len)
  result.dk=newSeq[float64](k.len)
  result.dv=newSeq[float64](v.len)
  for n in 0..<batch:
    for h in 0..<hq:
      let kvh=h div (hq div hkv)
      for t in 0..<tq:
        let qi=((n*hq+h)*tq+t)*d
        let kb=(n*hkv+kvh)*tk*d
        let visible=if causal: offset+t+1 else: tk
        var probabilities=newSeq[float64](visible)
        var maximum=NegInf
        for j in 0..<visible:
          var score=0.0
          for f in 0..<d: score+=q[qi+f]*k[kb+j*d+f]
          probabilities[j]=score*scale
          maximum=max(maximum,probabilities[j])
        var denominator=0.0
        for j in 0..<visible:
          probabilities[j]=exp(probabilities[j]-maximum)
          denominator+=probabilities[j]
        for j in 0..<visible:
          probabilities[j]/=denominator
          for f in 0..<d:
            result.output[qi+f]+=probabilities[j]*v[kb+j*d+f]
        # Independent scatter-style adjoint; device K/V uses a gather.
        var dp=newSeq[float64](visible)
        for j in 0..<visible:
          for f in 0..<d:
            dp[j]+=g[qi+f]*v[kb+j*d+f]
            result.dv[kb+j*d+f]+=probabilities[j]*g[qi+f]
        var mean=0.0
        for j in 0..<visible: mean+=probabilities[j]*dp[j]
        for j in 0..<visible:
          let ds=probabilities[j]*(dp[j]-mean)*scale
          for f in 0..<d:
            result.dq[qi+f]+=ds*k[kb+j*d+f]
            result.dk[kb+j*d+f]+=ds*q[qi+f]

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=16*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var cases=0
let memoryRows=newJArray()

proc qualify(q,k,v,g: Tensor; causal=false; offset=0) =
  let reference=oracle(values(q),values(k),values(v),values(g),q.shape,k.shape,causal,offset)
  let qd=toDevice(ctx,q)
  let kd=toDevice(ctx,k)
  let vd=toDevice(ctx,v)
  let gd=toDevice(ctx,g)
  var y,again: OpenClTensor
  var grad: OpenClAttentionGrads
  try:
    resetProfile(ctx)
    y=scaledDotProductAttention(qd,kd,vd,causal,offset)
    grad=scaledDotProductAttentionBackward(qd,kd,vd,gd,causal,offset)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.bytes==4*p.downloads.commands
    doAssert y.shape==q.shape and grad.query.shape==q.shape
    doAssert grad.key.shape==k.shape and grad.value.shape==v.shape
    check(toCpu(y),reference.output)
    check(toCpu(grad.query),reference.dq)
    check(toCpu(grad.key),reference.dk)
    check(toCpu(grad.value),reference.dv)
    again=scaledDotProductAttention(qd,kd,vd,causal,offset)
    exact(toCpu(y),toCpu(again))
    exact(toCpu(qd),q); exact(toCpu(kd),k)
    exact(toCpu(vd),v); exact(toCpu(gd),g)
  finally:
    close(grad)
    for t in [y,again,qd,kd,vd,gd]: close(t)
  doAssert deviceBytes(ctx)==0
  inc cases

proc qualifyShape(qs,ks: seq[int]; causal=false; offset=0) =
  qualify(fixture(qs,1),fixture(ks,5),fixture(ks,9),fixture(qs,13),causal,offset)

try:
  for cacheOn in [false,true]:
    setBufferCacheLimit(ctx,if cacheOn: 1024*1024 else: 0)
    qualifyShape(@[2,3,5,7],@[2,3,5,7])
    qualifyShape(@[2,3,5,7],@[2,3,5,7],true)
    qualifyShape(@[2,4,3,5],@[2,2,7,5])
    qualifyShape(@[2,4,3,5],@[2,2,7,5],true,4)
    qualifyShape(@[1,6,1,9],@[1,1,13,9],true,12)
    qualifyShape(@[1,1,1,1],@[1,1,1,1],true)
    qualifyShape(@[1,2,2,33],@[1,1,3,33])
    qualifyShape(@[1,2,2,257],@[1,1,3,257])
    qualifyShape(@[0,4,3,5],@[0,2,7,5],true,4)
    qualifyShape(@[2,4,0,5],@[2,2,7,5],true,7)
    qualifyShape(@[2,4,0,5],@[2,2,0,5])
    let q=fixture([2,4,3,10],2).slice(3,2,7)
    let k=fixture([2,2,7,10],6).slice(3,2,7)
    qualify(q,k,fixture(k.shape,7),fixture(q.shape,9),true,1)
    # Large finite scores: max subtraction must avoid exp(score) overflow.
    let largeQ=fixture([1,2,3,4],1)
    let largeK=fixture([1,1,4,4],4)
    for i in 0..<largeQ.numel: largeQ.basePtr[i]*=100'f32
    for i in 0..<largeK.numel: largeK.basePtr[i]*=100'f32
    qualify(largeQ,largeK,fixture(largeK.shape,6),fixture(largeQ.shape,8))
    # Uniform attention, including zero queries and tied scores.
    qualify(zeros([1,2,3,4]),zeros([1,1,5,4]),fixture([1,1,5,4],7),ones([1,2,3,4]))
    if cacheOn: doAssert bufferCacheSnapshot(ctx).reuses>0
    trimBufferCache(ctx)
    doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  setBufferCacheLimit(ctx,0)

  block causalIsolation:
    let q=fixture([1,4,3,5],1)
    let k=fixture([1,2,8,5],3)
    let v=fixture(k.shape,7)
    let g=fixture(q.shape,9)
    let k2=fixture(k.shape,3)
    let v2=fixture(v.shape,7)
    # Only keys 0..4 are visible for offset=2, queries=3.
    for h in 0..<2:
      for j in 5..<8:
        for f in 0..<5:
          k2.basePtr[(h*8+j)*5+f]=1e30'f32
          v2.basePtr[(h*8+j)*5+f]= -1e30'f32
    let qd=toDevice(ctx,q)
    let kd=toDevice(ctx,k)
    let vd=toDevice(ctx,v)
    let gd=toDevice(ctx,g)
    let kk=toDevice(ctx,k2)
    let vv=toDevice(ctx,v2)
    let a=scaledDotProductAttention(qd,kd,vd,true,2)
    let b=scaledDotProductAttention(qd,kk,vv,true,2)
    let da=scaledDotProductAttentionBackward(qd,kd,vd,gd,true,2)
    let db=scaledDotProductAttentionBackward(qd,kk,vv,gd,true,2)
    exact(toCpu(a),toCpu(b))
    exact(toCpu(da.query),toCpu(db.query))
    exact(toCpu(da.key),toCpu(db.key))
    exact(toCpu(da.value),toCpu(db.value))
    for t in [da.key,da.value]:
      let host=toCpu(t)
      for h in 0..<2:
        for j in 5..<8:
          for f in 0..<5: doAssert host.basePtr[(h*8+j)*5+f]==0'f32
    close(da); close(db)
    for t in [a,b,qd,kd,vd,gd,kk,vv]: close(t)
    inc cases

  block finiteDifferences:
    # Validate the independent FP64 scatter VJP by central differences;
    # then compare every native coefficient for that fixture.
    let qs = @[1,2,2,3]
    let ks = @[1,1,3,3]
    for causal in [false,true]:
      let offset=if causal: 1 else: 0
      let q=values(fixture(qs,1))
      let k=values(fixture(ks,5))
      let v=values(fixture(ks,9))
      let g=values(fixture(qs,13))
      let reference=oracle(q,k,v,g,qs,ks,causal,offset)
      proc objective(qq,kk,vv: seq[float64]): float64 =
        for i,z in oracle(qq,kk,vv,g,qs,ks,causal,offset).output: result+=z*g[i]
      for variable in 0..2:
        let length=if variable==0: q.len else: k.len
        for i in 0..<length:
          var qq=values(fixture(qs,1))
          var kk=values(fixture(ks,5))
          var vv=values(fixture(ks,9))
          const h=1e-5
          if variable==0: qq[i]+=h
          elif variable==1: kk[i]+=h
          else: vv[i]+=h
          let hi=objective(qq,kk,vv)
          if variable==0: qq[i]-=2*h
          elif variable==1: kk[i]-=2*h
          else: vv[i]-=2*h
          let lo=objective(qq,kk,vv)
          let expected=if variable==0: reference.dq[i]
                       elif variable==1: reference.dk[i] else: reference.dv[i]
          doAssert abs((hi-lo)/(2*h)-expected)<1e-7
      qualifyShape(qs,ks,causal,offset)

  block aliasedInputs:
    let host=fixture([2,2,3,5],3)
    let x=toDevice(ctx,host)
    let g=toDevice(ctx,ones(host.shape))
    let outp=scaledDotProductAttention(x,x,x,true)
    let grad=scaledDotProductAttentionBackward(x,x,x,g,true)
    let refResult=oracle(values(host),values(host),values(host),values(ones(host.shape)),
                         host.shape,host.shape,true,0)
    check(toCpu(outp),refResult.output)
    check(toCpu(grad.query),refResult.dq)
    check(toCpu(grad.key),refResult.dk)
    check(toCpu(grad.value),refResult.dv)
    exact(toCpu(x),host)
    close(grad); close(outp); close(g); close(x)
    inc cases

  block manualSgd:
    for causal in [false,true]:
      let qs = @[1,2,3,4]
      let ks = @[1,1,4,4]
      let offset=if causal: 1 else: 0
      let target=full(qs,0.2'f32)
      let td=toDevice(ctx,target)
      var q=toDevice(ctx,fixture(qs,1))
      var k=toDevice(ctx,fixture(ks,5))
      var v=toDevice(ctx,fixture(ks,9))
      var qr=values(fixture(qs,1))
      var kr=values(fixture(ks,5))
      var vr=values(fixture(ks,9))
      let tv=values(target)
      try:
        for step in 0..<12:
          let y=scaledDotProductAttention(q,k,v,causal,offset)
          let loss=mseLoss(y,td)
          let dy=mseGradient(y,td)
          let grad=scaledDotProductAttentionBackward(q,k,v,dy,causal,offset)
          let expectedY=oracle(qr,kr,vr,newSeq[float64](qr.len),qs,ks,causal,offset).output
          var expectedLoss=0.0
          var g=newSeq[float64](qr.len)
          for i,z in expectedY:
            let delta=z-tv[i]
            expectedLoss+=delta*delta/float64(qr.len)
            g[i]=2*delta/float64(qr.len)
          let refGrad=oracle(qr,kr,vr,g,qs,ks,causal,offset)
          check(toCpu(loss),@[expectedLoss])
          check(toCpu(grad.query),refGrad.dq)
          check(toCpu(grad.key),refGrad.dk)
          check(toCpu(grad.value),refGrad.dv)
          let rate=if step<6: 0.03'f32 else: 0.01'f32
          let nq=sgdCandidate(q,grad.query,rate)
          let nk=sgdCandidate(k,grad.key,rate)
          let nv=sgdCandidate(v,grad.value,rate)
          doAssert allFiniteGroup([nq,nk,nv])
          close(q); close(k); close(v)
          q=nq; k=nk; v=nv
          for i in 0..<qr.len: qr[i]-=float64(rate)*refGrad.dq[i]
          for i in 0..<kr.len:
            kr[i]-=float64(rate)*refGrad.dk[i]
            vr[i]-=float64(rate)*refGrad.dv[i]
          check(toCpu(q),qr); check(toCpu(k),kr); check(toCpu(v),vr)
          close(grad); close(dy); close(loss); close(y)
      finally:
        close(q); close(k); close(v); close(td)
      inc cases

  block invalidGeometry:
    let q=toDevice(ctx,ones([1,4,3,5]))
    let k=toDevice(ctx,ones([1,2,7,5]))
    let v=toDevice(ctx,ones([1,2,7,5]))
    let g=toDevice(ctx,ones([1,4,3,5]))
    let badHead=toDevice(ctx,ones([1,3,7,5]))
    let badWidth=toDevice(ctx,ones([1,2,7,6]))
    let badBatch=toDevice(ctx,ones([2,2,7,5]))
    let rank3=toDevice(ctx,ones([2,7,5]))
    let emptyK=toDevice(ctx,zeros([1,2,0,5]))
    let zeroHead=toDevice(ctx,zeros([1,0,3,5]))
    let zeroWidth=toDevice(ctx,zeros([1,4,3,0]))
    let other=newOpenClContext(deviceKind=kind)
    let foreign=toDevice(other,ones([1,2,7,5]))
    let used=deviceBytes(ctx)
    rejected: discard scaledDotProductAttention(nil,k,v)
    rejected: discard scaledDotProductAttention(q,badHead,badHead)
    rejected: discard scaledDotProductAttention(q,badWidth,badWidth)
    rejected: discard scaledDotProductAttention(q,badBatch,badBatch)
    rejected: discard scaledDotProductAttention(rank3,k,v)
    rejected: discard scaledDotProductAttention(q,k,badWidth)
    rejected: discard scaledDotProductAttention(q,emptyK,emptyK)
    rejected: discard scaledDotProductAttention(zeroHead,k,v)
    rejected: discard scaledDotProductAttention(zeroWidth,k,v)
    rejected: discard scaledDotProductAttention(q,foreign,v)
    rejected: discard scaledDotProductAttention(q,k,v,false,1)
    rejected: discard scaledDotProductAttention(q,k,v,true,-1)
    rejected: discard scaledDotProductAttention(q,k,v,true,5)
    rejected: discard scaledDotProductAttention(q,k,v,true,high(int))
    rejected: discard scaledDotProductAttentionBackward(q,k,v,k)
    for bad in [NaN.float32,Inf.float32,NegInf.float32]:
      let bq=toDevice(ctx,full([1,4,3,5],bad))
      let bk=toDevice(ctx,full([1,2,7,5],bad))
      rejected: discard scaledDotProductAttention(bq,k,v)
      rejected: discard scaledDotProductAttention(q,bk,v)
      rejected: discard scaledDotProductAttention(q,k,bk,true,0)
      rejected: discard scaledDotProductAttentionBackward(q,k,v,bq)
      close(bq); close(bk)
    doAssert deviceBytes(ctx)==used
    close(foreign); close(other)
    for t in [q,k,v,g,badHead,badWidth,badBatch,rank3,emptyK,zeroHead,zeroWidth]: close(t)
    rejected: discard scaledDotProductAttention(q,k,v)
    inc cases

  block numericalOverflow:
    let q=toDevice(ctx,full([1,2,2,2],1e30'f32))
    let k=toDevice(ctx,full([1,1,2,2],1e30'f32))
    let v=toDevice(ctx,ones([1,1,2,2]))
    let g=toDevice(ctx,ones([1,2,2,2]))
    let small=toDevice(ctx,ones([1,2,2,2]))
    let smallK=toDevice(ctx,ones([1,1,2,2]))
    let hugeV=toDevice(ctx,full([1,1,2,2],1e30'f32))
    let hugeG=toDevice(ctx,full([1,2,2,2],1e30'f32))
    let used=deviceBytes(ctx)
    var failed=false
    try: close(scaledDotProductAttention(q,k,v))
    except OpenClNumericalError: failed=true
    doAssert failed
    failed=false
    try: close(scaledDotProductAttentionBackward(q,k,v,g))
    except OpenClNumericalError: failed=true
    doAssert failed
    failed=false
    try: close(scaledDotProductAttentionBackward(small,smallK,hugeV,hugeG))
    except OpenClNumericalError: failed=true
    doAssert failed and deviceBytes(ctx)==used
    for t in [q,k,v,g,small,smallK,hugeV,hugeG]: close(t)
    inc cases

  block linearMemoryAndBudget:
    # The explicit limit is smaller than even one Tq*Tk score matrix.
    # Measure all live inputs, gradients and intermediate buffers.
    for length in [128,256,512]:
      let qs = @[1,2,length,4]
      let ks = @[1,1,length,4]
      let qh=fixture(qs,1)
      let kh=fixture(ks,5)
      let vh=fixture(ks,9)
      let gh=fixture(qs,13)
      let small=newProfiledOpenClContext(deviceKind=kind,memoryLimit=192*length)
      try:
        let q=toDevice(small,qh)
        let k=toDevice(small,kh)
        let v=toDevice(small,vh)
        let g=toDevice(small,gh)
        let baseline=deviceBytes(small)
        let qr=qh.numel div 4
        let bound=baseline+4*(qh.numel+kh.numel+vh.numel+3*qr)
        resetProfile(small)
        let grad=scaledDotProductAttentionBackward(q,k,v,g,true)
        let p=profileSnapshot(small)
        doAssert p.timingsComplete and p.uploads.commands==0
        doAssert p.downloads.bytes==4*p.downloads.commands
        doAssert p.peakBytes==uint64(bound)
        doAssert p.peakBytes<uint64(4*2*length*length)
        doAssert allFiniteGroup([grad.query,grad.key,grad.value])
        memoryRows.add(%*{"length":length,"peak_bytes":p.peakBytes,
          "input_bytes":baseline,"scratch_bytes":12*qr,
          "quadratic_score_bytes":4*2*length*length,
          "limit_bytes":192*length})
        close(grad)
        # Fill just enough live memory to make the final scratch allocation fail.
        let ballast=toDevice(small,zeros([(192*length-bound+4) div 4]))
        let before=deviceBytes(small)
        var failed=false
        try: close(scaledDotProductAttentionBackward(q,k,v,g,true))
        except OpenClMemoryError: failed=true
        doAssert failed and deviceBytes(small)==before
        exact(toCpu(q),qh); exact(toCpu(k),kh)
        exact(toCpu(v),vh); exact(toCpu(g),gh)
        close(ballast)
        let recovered=scaledDotProductAttentionBackward(q,k,v,g,true)
        let reference=oracle(values(qh),values(kh),values(vh),values(gh),qs,ks,true,0)
        check(toCpu(recovered.query),reference.dq)
        check(toCpu(recovered.key),reference.dk)
        check(toCpu(recovered.value),reference.dv)
        close(recovered)
        for t in [q,k,v,g]: close(t)
        doAssert deviceBytes(small)==0
      finally: close(small)
      inc cases

  doAssert deviceBytes(ctx)==0 and bufferCacheSnapshot(ctx).reservedBytes==0
  let report = %*{"schema":"nimml-opencl-attention/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "fp64_forward_and_vjp":true,"finite_difference_oracle":true,
    "cache_on_off":true,"manual_sgd_steps_per_mask":12,
    "linear_memory":memoryRows,"outstanding_device_bytes":deviceBytes(ctx)}
  let path=getEnv("NIMML_OPENCL_ATTN_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL attention: ",cases," groups; hardware GPU: ",info.isGpu
finally: close(ctx)
