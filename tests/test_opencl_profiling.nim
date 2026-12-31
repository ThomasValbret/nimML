## Actual OpenCL profiling contracts; no latency threshold or GPU fallback.
import std/[os,json,math]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]), $i

proc equalState(a,b: OpenClModel) =
  let pa=parametersToCpu(a)
  let pb=parametersToCpu(b)
  let oa=optimizerStateToCpu(a)
  let ob=optimizerStateToCpu(b)
  doAssert oa.config == ob.config and oa.steps == ob.steps
  for pair in [(pa.weights,pb.weights),(pa.biases,pb.biases),
    (oa.firstWeights,ob.firstWeights),(oa.secondWeights,ob.secondWeights),
    (oa.firstBiases,ob.firstBiases),(oa.secondBiases,ob.secondBiases)]:
    doAssert pair[0].len == pair[1].len
    for i in 0..<pair[0].len: exact(pair[0][i],pair[1][i])

proc source(cnn: bool): Model =
  if cnn:
    result=sequential(conv2d(1,2,3,3,pH=1,pW=1),activationLayer("relu"),
      maxPool2d(2,2),conv2d(2,2,1,1),activationLayer("relu"),avgPool2d(2,2),
      flatten(),dense(2,4),activationLayer("relu"),dense(4,3))
  else:
    result=sequential(dense(5,4),activationLayer("relu"),dense(4,3))
  for i,p in result.params:
    for j in 0..<p.numel:
      p.basePtr[j]=if p.shape.len==1: 0.1'f32 else: float32((j+i) mod 7-3)*0.03'f32

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let plain=newOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu == (kind==oclGpu)
var cases=0
try:
  block constructors:
    rejected: discard profileSnapshot(plain)
    rejected: resetProfile(plain)
    rejected: discard newProfiledOpenClContext(deviceIndex = -1)
    rejected: discard newProfiledOpenClContext(memoryLimit = -1)
    rejected: discard newProfiledOpenClContext(libraryPath="/missing/nimml-opencl-profile")
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.liveBytes==0 and p.peakBytes==0
    inc cases
  block exactAccounting:
    resetProfile(ctx)
    let storage=empty([3,5])
    for i in 0..<storage.numel: storage.basePtr[i]=float32(i-5)
    let host=storage.slice(1,1,4)
    let a=toDevice(ctx,host)
    let b=toDevice(ctx,host)
    let output=add(a,b)
    let observed=toCpu(output)
    let expected=host.contiguous
    for i in 0..<expected.numel: expected.basePtr[i] *= 2
    exact(observed,expected)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete
    doAssert p.uploads.commands==2 and p.uploads.bytes==72
    doAssert p.downloads.commands==1 and p.downloads.bytes==36
    doAssert p.kernels.commands==1 and p.kernels.bytes==0
    doAssert p.allocations==3 and p.frees==0 and p.allocatedBytes==108
    doAssert p.liveBuffers==3 and p.liveBytes==108 and p.peakBytes==108
    doAssert profileSnapshot(ctx)==p
    resetProfile(ctx)
    let baseline=profileSnapshot(ctx)
    doAssert baseline.liveBytes==108 and baseline.peakBytes==108 and baseline.allocations==0
    close(output); close(b); close(a)
    let freed=profileSnapshot(ctx)
    doAssert freed.frees==3 and freed.allocations==0 and freed.liveBytes==0 and freed.liveBuffers==0
    doAssert freed.peakBytes==108 and freed.timingsComplete
    inc cases
  block emptyBuffers:
    resetProfile(ctx)
    let x=toDevice(ctx,zeros([0,5]))
    let y=relu(x)
    doAssert toCpu(y).shape == @[0,5]
    close(y); close(x)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.allocations==0 and p.frees==0
    doAssert p.kernels.commands==0 and p.uploads.commands==0 and p.downloads.commands==0
    inc cases
  block groupedFinite:
    let a=toDevice(ctx,ones([257]))
    let b=toDevice(ctx,ones([3,171]))
    let c=toDevice(ctx,ones([1]))
    let e=toDevice(ctx,zeros([0,5]))
    let other=newOpenClContext(deviceKind=kind)
    let foreign=toDevice(other,zeros([0]))
    try:
      for group in [@[a,b],@[a,b,c],@[e,b,e],@[e,e,c],@[a,a,b]]:
        let used=deviceBytes(ctx)
        resetProfile(ctx)
        doAssert allFiniteGroup(group)
        let p=profileSnapshot(ctx)
        doAssert p.timingsComplete and p.kernels.commands==2
        doAssert p.downloads.commands==1 and p.downloads.bytes==4
        doAssert p.allocations==2 and p.frees==2
        doAssert p.uploads.commands==0 and p.liveBytes==uint64(used)
        # Partial scratch uses maximum blocks, not combined lengths.
        var maxCount=0
        for value in group: maxCount=max(maxCount,value.numel)
        doAssert p.allocatedBytes==uint64(4*((maxCount-1) div 256+2))
        doAssert deviceBytes(ctx)==used
      resetProfile(ctx)
      let before=profileSnapshot(ctx)
      doAssert allFiniteGroup([e,e,e])
      rejected: discard allFiniteGroup(newSeq[OpenClTensor]())
      rejected: discard allFiniteGroup([a,b,c,e])
      rejected: discard allFiniteGroup([a,OpenClTensor(nil)])
      rejected: discard allFiniteGroup([e,foreign])
      doAssert profileSnapshot(ctx)==before
      # Validate every slot, including tails and nonfinite entries in a
      # tensor shorter than the largest operand.
      for bad in [NaN.float32,Inf.float32,NegInf.float32]:
        for slot in 0..<3:
          for position in [0,255,256]:
            let host=ones([257])
            host.basePtr[position]=bad
            let invalid=toDevice(ctx,host)
            try:
              var group=[a,b,c]
              group[slot]=invalid
              doAssert not allFiniteGroup(group)
              doAssert not allFinite(invalid)
            finally: close(invalid)
      doAssert allFiniteGroup([a])
      doAssert allFiniteGroup([e])
      close(e)
      rejected: discard allFiniteGroup([a,e])
    finally:
      close(foreign); close(other)
      close(e); close(c); close(b); close(a)
    doAssert deviceBytes(ctx)==0
    inc cases
  block finiteGroupBudget:
    # First partial allocation fits, the final scalar does not. No result or
    # temporary survives; retry succeeds once a four-byte ballast is released.
    let limited=newProfiledOpenClContext(deviceKind=kind,memoryLimit=16)
    let a=toDevice(limited,ones([1]))
    let b=toDevice(limited,ones([1]))
    let ballast=toDevice(limited,ones([1]))
    try:
      resetProfile(limited)
      var failed=false
      try: discard allFiniteGroup([a,b])
      except OpenClMemoryError: failed=true
      doAssert failed and deviceBytes(limited)==12
      let p=profileSnapshot(limited)
      doAssert p.allocationFailures==1 and p.allocations==1 and p.frees==1
      close(ballast)
      resetProfile(limited)
      doAssert allFiniteGroup([a,b])
      doAssert deviceBytes(limited)==8
      exact(toCpu(a),ones([1]))
      exact(toCpu(b),ones([1]))
    finally:
      close(ballast); close(b); close(a); close(limited)
    inc cases
  block scalarMatmulReference:
    let a=empty([9,17])
    let b=empty([17,11])
    for i in 0..<a.numel: a.basePtr[i]=float32(i mod 19-9)/32'f32
    for i in 0..<b.numel: b.basePtr[i]=float32(i mod 23-11)/64'f32
    let da=toDevice(ctx,a)
    let db=toDevice(ctx,b)
    resetProfile(ctx)
    let dc=matmul(da,db)
    let measured=profileSnapshot(ctx)
    doAssert measured.timingsComplete and measured.kernels.commands==1
    doAssert measured.uploads.commands==0 and measured.downloads.commands==0
    let outp=toCpu(dc)
    for i in 0..<9:
      for j in 0..<11:
        var reference=0.0
        for k in 0..<17: reference += float64(a[i,k])*float64(b[k,j])
        doAssert abs(float64(outp[i,j])-reference) < 1e-6
    close(dc); close(db); close(da)
    inc cases
  block budgetFailure:
    let small=newProfiledOpenClContext(deviceKind=kind,memoryLimit=16)
    let x=toDevice(small,ones([4]))
    resetProfile(small)
    rejected: discard relu(x)
    let p=profileSnapshot(small)
    doAssert p.allocationFailures==1 and p.liveBytes==16 and p.peakBytes==16
    doAssert p.kernels.commands==0 and p.allocations==0
    exact(toCpu(x),ones([4]))
    close(x)
    doAssert profileSnapshot(small).liveBytes==0
    close(small)
    rejected: discard profileSnapshot(small)
    rejected: resetProfile(small)
    inc cases
  block isolatedContexts:
    let other=newProfiledOpenClContext(deviceKind=kind)
    resetProfile(ctx)
    let before=profileSnapshot(ctx)
    let x=toDevice(other,ones([3]))
    let y=relu(x)
    doAssert profileSnapshot(ctx)==before
    let z=toDevice(ctx,ones([3]))
    let own=profileSnapshot(ctx)
    rejected: discard add(z,x)
    doAssert profileSnapshot(ctx)==own
    close(z); close(y); close(x); close(other)
    inc cases

  for cnn in [false,true]:
    for objective in [oclMse,oclSparseCrossEntropy]:
      for optimizer in [openClSgd(),openClAdam(),openClAdamW()]:
        let cpu=source(cnn)
        let inputShape=if cnn: @[1,4,4] else: newSeq[int]()
        let a=toOpenCl(cpu,ctx,inputShape=inputShape,optimizer=optimizer,lossKind=objective)
        let b=toOpenCl(cpu,plain,inputShape=inputShape,optimizer=optimizer,lossKind=objective)
        let x=empty(if cnn: @[5,1,4,4] else: @[5,5])
        for i in 0..<x.numel: x.basePtr[i]=float32(i mod 13+1)*0.07'f32
        let y=if objective==oclMse: full([5,3],0.2'f32) else: zeros([5,1])
        if objective==oclSparseCrossEntropy:
          for i in 0..<5: y[i,0]=float32(i mod 3)
        let ax=toDevice(ctx,x)
        let ay=toDevice(ctx,y)
        let bx=toDevice(plain,x)
        let by=toDevice(plain,y)
        for step in 0..<4:
          resetProfile(ctx)
          let lossA=trainStep(a,ax,ay,learningRate=0.01'f32)
          let p=profileSnapshot(ctx)
          doAssert p.timingsComplete and p.allocationFailures==0
          doAssert p.kernels.commands>0 and p.uploads.commands==0
          # Finite flags and loss only: every internal read is one FP32 scalar.
          doAssert p.downloads.commands>0 and p.downloads.bytes==4*p.downloads.commands
          doAssert p.liveBytes==uint64(deviceBytes(ctx)) and p.peakBytes>=p.liveBytes
          let lossB=trainStep(b,bx,by,learningRate=0.01'f32)
          doAssert cast[uint32](lossA)==cast[uint32](lossB)
          equalState(a,b)
        exact(predict(a,x),predict(b,x))
        close(by); close(bx); close(ay); close(ax); close(b); close(a)
        doAssert deviceBytes(ctx)==0 and deviceBytes(plain)==0
        doAssert profileSnapshot(ctx).liveBuffers==0
        inc cases
  let report = %*{"schema":"nimml-opencl-profiling-tests/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "timer_resolution_ns":profileSnapshot(ctx).timerResolutionNs,
    "profiled_vs_plain_training_bitwise":true,"resident_scalar_readbacks_only":true,
    "outstanding_device_bytes":deviceBytes(ctx)}
  let path=getEnv("NIMML_OPENCL_PROFILE_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL profiling: ",cases," groups; hardware GPU: ",info.isGpu
finally:
  close(plain)
  close(ctx)
shutdownPool()
