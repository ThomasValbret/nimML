## Diagnostic scoped timings, not a CPU/GPU speed comparison.
## Usage: bench_opencl_profile OUTPUT.json [--cpu-test] [--cache]
import std/[os,json,monotimes,times,algorithm]
import nimml
import nimml/gpu

proc source(): Model =
  result=sequential(conv2d(1,4,3,3,pH=1,pW=1),activationLayer("relu"),maxPool2d(2,2),
    conv2d(4,4,1,1),activationLayer("relu"),avgPool2d(2,2),flatten(),dense(16,10))
  for i,p in result.params:
    for j in 0..<p.numel:
      p.basePtr[j]=if p.shape.len==1: 0.1'f32 else: float32((j+i) mod 17-8)*0.02'f32

proc appendBits(signature: var seq[uint32]; t: Tensor) =
  let c=t.contiguous
  for i in 0..<t.numel: signature.add(cast[uint32](c.basePtr[i]))

proc measure(kind: OpenClDeviceKind; scenario: string; profiled: bool; cacheEnabled=false):
             tuple[report:JsonNode,signature:seq[uint32]] =
  let ctx=if profiled: newProfiledOpenClContext(deviceKind=kind,memoryLimit=64*1024*1024)
          else: newOpenClContext(deviceKind=kind,memoryLimit=64*1024*1024)
  defer: close(ctx)
  if cacheEnabled: setBufferCacheLimit(ctx,1024*1024)
  let info=ctx.deviceInfo
  doAssert info.isGpu == (kind==oclGpu)
  let gemm=scenario=="gemm_resident"
  let streaming=scenario=="cnn_train_streaming"
  let x=if gemm: ones([64,128]) else: empty([8,1,8,8])
  let y=if gemm: full([128,64],0.5'f32) else: zeros([8,1])
  if not gemm:
    for i in 0..<x.numel: x.basePtr[i]=float32(i mod 31+1)/32'f32
    for i in 0..<8: y[i,0]=float32(i mod 10)
  var model: OpenClModel
  if not gemm:
    model=toOpenCl(source(),ctx,inputShape=[1,8,8],
      optimizer=openClAdamW(weightDecay=0.001'f32),lossKind=oclSparseCrossEntropy)
  defer: close(model)
  var dx,dy: OpenClTensor
  if not streaming:
    dx=toDevice(ctx,x)
    dy=toDevice(ctx,y)
  defer: close(dx)
  defer: close(dy)
  const warmup=2
  const repeats=7
  var samples: seq[int64]
  let profiles=newJArray()
  let cacheSamples=newJArray()
  for i in 0..<warmup+repeats:
    if profiled: resetProfile(ctx)
    let beforeCache=bufferCacheSnapshot(ctx)
    let started=getMonoTime()
    var loss=0'f32
    if gemm:
      let outp=matmul(dx,dy)
      close(outp) # output release included in the observed scope
    elif streaming:
      var sx,sy: OpenClTensor
      try:
        sx=toDevice(ctx,x)
        sy=toDevice(ctx,y)
        loss=trainStep(model,sx,sy,learningRate=0.01'f32)
      finally:
        close(sy)
        close(sx)
    else:
      loss=trainStep(model,dx,dy,learningRate=0.01'f32)
    let ns=(getMonoTime()-started).inNanoseconds
    if not gemm: result.signature.add(cast[uint32](loss))
    if i>=warmup:
      doAssert ns>0
      samples.add(ns)
      let afterCache=bufferCacheSnapshot(ctx)
      doAssert not afterCache.countersSaturated and not afterCache.reuseBlocked
      doAssert afterCache.releaseErrors==0
      let creates=afterCache.nativeCreates-beforeCache.nativeCreates
      let reuses=afterCache.reuses-beforeCache.reuses
      let releases=afterCache.releaseCalls-beforeCache.releaseCalls
      doAssert afterCache.createCalls-beforeCache.createCalls==creates
      cacheSamples.add(%*{"native_creates":creates,"reuses":reuses,"release_calls":releases,
        "cached_bytes":afterCache.cachedBytes,"cached_buffers":afterCache.cachedBuffers,
        "reserved_bytes":afterCache.reservedBytes,"peak_reserved_bytes":afterCache.peakReservedBytes})
      if profiled:
        let p=profileSnapshot(ctx)
        doAssert p.timingsComplete and p.allocationFailures==0
        doAssert p.kernels.commands>0
        doAssert p.uploads.bytes == (if streaming: uint64((x.numel+y.numel)*4) else: 0'u64)
        doAssert p.downloads.bytes==4*p.downloads.commands
        if not gemm:
          # Lot 99 measured 124 kernels, 46 scalar reads and 135 resident
          # allocations per step on this exact workload. These deterministic
          # ceilings guard the grouped-validation change, not latency.
          doAssert p.kernels.commands<=74
          doAssert p.downloads.commands<=21
          doAssert p.allocations<=(if streaming: 87'u64 else: 85'u64)
        doAssert creates+reuses==p.allocations
        if cacheEnabled:
          doAssert creates*2<=p.allocations # structural count gate, never wall time
          doAssert reuses>0
        else: doAssert creates==p.allocations and reuses==0
        profiles.add(%p)
  # Correctness checks/readbacks are outside every recorded scope.
  if gemm:
    let outp=matmul(dx,dy)
    let observed=toCpu(outp)
    close(outp)
    for i in 0..<observed.numel: doAssert observed.basePtr[i]==64'f32
    appendBits(result.signature,observed)
  else:
    doAssert trainingSteps(model)==warmup+repeats
    let parameters=parametersToCpu(model)
    let state=optimizerStateToCpu(model)
    for values in [parameters.weights,parameters.biases,state.firstWeights,
      state.secondWeights,state.firstBiases,state.secondBiases]:
      for t in values: appendBits(result.signature,t)
  let ordered=samples.sorted()
  let median=ordered[ordered.len div 2]
  let p90=ordered[(9*ordered.len+9) div 10-1]
  close(dy); close(dx); close(model)
  doAssert deviceBytes(ctx)==0
  if profiled: doAssert profileSnapshot(ctx).liveBuffers==0
  let idle=bufferCacheSnapshot(ctx)
  trimBufferCache(ctx)
  doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  result.report = %*{"scenario":scenario,"profiled":profiled,"cache_enabled":cacheEnabled,
    "cache_samples":cacheSamples,"idle_bytes_before_trim":idle.cachedBytes,
    "reserved_bytes_after_trim":bufferCacheSnapshot(ctx).reservedBytes,
    "warmup":warmup,"repeats":repeats,"wall_samples_ns":samples,
    "wall_median_ns":median,"wall_p90_ns":p90,"profiles":profiles,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "outstanding_device_bytes":deviceBytes(ctx)}

proc main() =
  let args=commandLineParams()
  doAssert args.len in 1..3
  var cpu,cacheMode: bool
  for i in 1..<args.len:
    case args[i]
    of "--cpu-test":
      doAssert not cpu
      cpu=true
    of "--cache":
      doAssert not cacheMode
      cacheMode=true
    else: raise newException(ValueError,"Unknown benchmark option")
  let kind=if cpu: oclCpuTest else: oclGpu
  let rows=newJArray()
  for index,scenario in ["gemm_resident","cnn_train_resident","cnn_train_streaming"]:
    # Alternating pair order avoids always warming the driver for the profiler.
    let first=if cacheMode: measure(kind,scenario,true,index mod 2==0)
              else: measure(kind,scenario,index mod 2==0)
    let second=if cacheMode: measure(kind,scenario,true,index mod 2!=0)
               else: measure(kind,scenario,index mod 2!=0)
    doAssert first.signature==second.signature,"instrumentation/cache changed numerical state: " & scenario
    rows.add(first.report)
    rows.add(second.report)
  let schema=if cacheMode: "nimml-opencl-cache-benchmark/v1" else: "nimml-opencl-profile-benchmark/v1"
  let report = %*{"schema":schema,"success":true,"cache_comparison":cacheMode,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,
    "profiled_vs_plain_bitwise":not cacheMode,"cache_on_off_bitwise":cacheMode,"rows":rows,
    "lot99_reference_counts":{"kernels":124,"scalar_reads":46,
      "resident_allocations":135,"streamed_allocations":137},
    "lot100_count_ceilings":{"kernels":74,"scalar_reads":21,
      "resident_allocations":85,"streamed_allocations":87},
    "notes":"Single-host diagnostic; no timing threshold. Device events and host clocks are distinct. Startup and validation readbacks excluded. Profile overhead included in profiled wall timings."}
  writeFile(args[0],$report)
  echo "PASS OpenCL diagnostic: six scoped runs; all paired results identical"

main()
shutdownPool()
