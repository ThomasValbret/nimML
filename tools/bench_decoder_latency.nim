## Same source compiled against each pinned decoder engine.
## Timing uses ordinary synchronous contexts; event diagnostics are separate.
import std/[os,json,tables,monotimes,times,math]
import nimml
import nimml/gpu

const Warmup=2
const Repeats=3
const MemoryLimit=128*1024*1024
const CacheLimit=16*1024*1024

proc observe(data: var Table[string,Tensor]; name: string; value: OpenClTensor) =
  let host=toCpu(value)
  if data.hasKey(name):
    let old=data[name]
    doAssert old.shape==host.shape
    for i in 0..<old.numel:
      doAssert cast[uint32](old.basePtr[i])==cast[uint32](host.basePtr[i]),
        "Nonrepeatable decoder observation: " & name & " coefficient " & $i
  else:
    for i in 0..<host.numel:
      doAssert classify(host.basePtr[i]) notin {fcNan,fcInf,fcNegInf}
    data[name]=host

proc scope(ctx: OpenClContext; profiled: bool; before: OpenClBufferCacheStats;
           wallNs: int64; phase: string; prefix,trial,step: int): JsonNode =
  let after=bufferCacheSnapshot(ctx)
  doAssert wallNs>0 and not after.countersSaturated and not after.reuseBlocked
  doAssert after.releaseErrors==0 and after.reservedBytes<=uint64(MemoryLimit)
  let creates=after.nativeCreates-before.nativeCreates
  let reuses=after.reuses-before.reuses
  doAssert after.createCalls-before.createCalls==creates
  result = %*{"phase":phase,"trial":trial,"step":step,"prefix_tokens":prefix,
    "wall_ns":wallNs,"native_creates":creates,"reuses":reuses,
    "release_calls":after.releaseCalls-before.releaseCalls,
    "evictions":after.evictions-before.evictions,"live_bytes":after.liveBytes,
    "reserved_bytes":after.reservedBytes,"lifetime_peak_reserved_bytes":after.peakReservedBytes}
  if profiled:
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.allocationFailures==0
    doAssert p.uploads.commands==0 and p.downloads.bytes==4*p.downloads.commands
    doAssert p.kernels.commands>0 and p.allocations==creates+reuses
    result["profile"] = %p

proc run(directory:string; ids:Tensor; steps:int; kind:OpenClDeviceKind;
         cacheOn,profiled:bool; data:var Table[string,Tensor]): JsonNode =
  let contextStart=getMonoTime()
  let ctx=if profiled: newProfiledOpenClContext(deviceKind=kind,memoryLimit=MemoryLimit)
          else: newOpenClContext(deviceKind=kind,memoryLimit=MemoryLimit)
  let contextNs=(getMonoTime()-contextStart).inNanoseconds
  defer: close(ctx)
  let info=ctx.deviceInfo
  doAssert info.isGpu==(kind==oclGpu)
  if cacheOn: setBufferCacheLimit(ctx,CacheLimit)
  let modelStart=getMonoTime()
  let m=loadOpenClLlama(ctx,directory)
  let modelNs=(getMonoTime()-modelStart).inNanoseconds
  defer: close(m)
  let modelBytes=deviceBytes(ctx)
  let batch=ids.shape[0]
  let tokens=ids.shape[1]
  let sessionStart=getMonoTime()
  let s=newOpenClDecoderSession(m,batch,tokens+steps)
  let sessionNs=(getMonoTime()-sessionStart).inNanoseconds
  defer: close(s)
  let capacityBytes=deviceBytes(ctx)-modelBytes
  let c=decoderConfig(m)
  doAssert capacityBytes==8*decoderLayerCount(m)*batch*c.kvHeads*(tokens+steps)*
    (c.modelDim div c.queryHeads)
  let input=toDevice(ctx,ids)
  defer: close(input)
  let rows=newJArray()
  let repeats=if profiled: 1 else: Repeats
  when declared(decoderKernelCacheSnapshot):
    var warmedKernelStats: OpenClDecoderKernelCacheStats
  for i in 0..<Warmup+repeats:
    resetDecoderSession(s)
    let measured=i>=Warmup
    if profiled: resetProfile(ctx)
    let before=bufferCacheSnapshot(ctx)
    let start=getMonoTime()
    var logits=decode(s,input)
    let ns=(getMonoTime()-start).inNanoseconds
    try:
      doAssert decoderLength(s)==tokens
      if measured:
        rows.add(scope(ctx,profiled,before,ns,"prefill",tokens,i-Warmup,-1))
        observe(data,"prefill",logits)
      for step in 0..<steps:
        if profiled: resetProfile(ctx)
        let beforeStep=bufferCacheSnapshot(ctx)
        let started=getMonoTime()
        let next=greedyNextTokens(logits)
        try:
          close(logits)
          logits=decode(s,next)
          let elapsed=(getMonoTime()-started).inNanoseconds
          doAssert decoderLength(s)==tokens+step+1
          if measured:
            rows.add(scope(ctx,profiled,beforeStep,elapsed,"greedy_decode",
                           tokens+step,i-Warmup,step))
            observe(data,"token_" & $step,next)
            observe(data,"logits_" & $step,logits)
        finally: close(next)
    finally: close(logits)
    when declared(decoderKernelCacheSnapshot):
      if i==Warmup-1: warmedKernelStats=decoderKernelCacheSnapshot(ctx)
  close(input); close(s); close(m)
  doAssert deviceBytes(ctx)==0
  let idle=bufferCacheSnapshot(ctx).cachedBytes
  trimBufferCache(ctx)
  doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  result = %*{"profiled":profiled,"cache_on":cacheOn,"warmup":Warmup,"repeats":repeats,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"context_ns":contextNs,"model_load_ns":modelNs,
    "session_setup_ns":sessionNs,"model_bytes":modelBytes,"kv_capacity_bytes":capacityBytes,
    "idle_bytes_before_trim":idle,"outstanding_device_bytes":deviceBytes(ctx),
    "reserved_bytes_after_trim":bufferCacheSnapshot(ctx).reservedBytes,"samples":rows}
  when declared(decoderKernelCacheSnapshot):
    let ks=decoderKernelCacheSnapshot(ctx)
    doAssert not ks.blocked and not ks.countersSaturated
    doAssert ks.creationFailures==0 and ks.releaseErrors==0
    if kind==oclCpuTest:
      doAssert ks.enabled and ks.entries in 1'u64..16'u64
      doAssert ks.creates==warmedKernelStats.creates
      doAssert ks.createCalls==warmedKernelStats.createCalls
      doAssert ks.entries==warmedKernelStats.entries
      doAssert ks.releaseCalls==warmedKernelStats.releaseCalls
      doAssert ks.hits>warmedKernelStats.hits
    else:
      doAssert not ks.enabled and ks.entries==0 and ks.hits==0 and ks.creates==0
    result["decoder_kernel_cache"] = %ks
    result["decoder_kernel_cache_after_warmup"] = %warmedKernelStats

proc main() =
  let args=commandLineParams()
  doAssert args.len==4 and args[2] in ["off","on"] and args[3] in ["plain","diagnostic"]
  let request=parseJson(readFile(args[0] / "request.json"))
  let prompt=request["prompt"]
  let batch=prompt.len
  let tokens=prompt[0].len
  let steps=request["steps"].getInt()
  doAssert batch>0 and tokens>0 and steps>0
  let ids=empty([batch,tokens])
  for b in 0..<batch:
    doAssert prompt[b].len==tokens
    for t in 0..<tokens: ids.basePtr[b*tokens+t]=float32(prompt[b][t].getInt())
  let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
  doAssert selection in ["cpu","gpu"]
  let kind=if selection=="cpu": oclCpuTest else: oclGpu
  var observations=initTable[string,Tensor]()
  let plain=run(args[0],ids,steps,kind,args[2]=="on",false,observations)
  var diagnostic=newJNull()
  if args[3]=="diagnostic":
    diagnostic=run(args[0],ids,steps,kind,args[2]=="on",true,observations)
  saveF32(args[1] & ".safetensors",observations)
  let report = %*{"schema":"nimml-decoder-latency-worker/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,
    "batch":batch,"prompt_tokens":tokens,"steps":steps,
    "plain":plain,"diagnostic":diagnostic}
  writeFile(args[1] & ".json",$report)
  echo "PASS decoder latency worker: ",batch,"x",tokens," cache=",args[2]

main()
shutdownPool()
