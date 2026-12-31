## Consume actual Transformers-created local SafeTensors. No reference data
## is supplied to the native computation other than checkpoint and prompt.
import std/[os,json,tables]
import nimml
import nimml/gpu

let args=commandLineParams()
doAssert args.len==3 and args[2] in ["off","on"]
let directory=args[0]
let output=args[1]
let cacheOn=args[2]=="on"
let request=parseJson(readFile(directory / "request.json"))
let prompt=request["prompt"]
let batch=prompt.len
let tokens=prompt[0].len
let steps=request["steps"].getInt()
let ids=empty([batch,tokens])
for b in 0..<batch:
  doAssert prompt[b].len==tokens
  for t in 0..<tokens: ids.basePtr[b*tokens+t]=float32(prompt[b][t].getInt())
let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=32*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var observations=initTable[string,Tensor]()
let profiles=newJArray()
try:
  if cacheOn: setBufferCacheLimit(ctx,2*1024*1024)
  let m=loadOpenClLlama(ctx,directory)
  defer: close(m)
  let s=newOpenClDecoderSession(m,batch,tokens+steps)
  defer: close(s)
  observations["full_prompt"]=predict(m,ids)
  var logits: OpenClTensor
  defer: close(logits)
  var offset=0
  for i,item in request["chunks"].elems:
    let length=item.getInt()
    let x=toDevice(ctx,ids.slice(1,offset,offset+length))
    close(logits)
    logits=decode(s,x)
    close(x)
    observations["chunk_" & $i]=toCpu(logits)
    offset+=length
  doAssert offset==tokens
  # Each next token remains resident for the following decoder step.
  for i in 0..<steps:
    resetProfile(ctx)
    let token=greedyNextTokens(logits)
    close(logits)
    logits=decode(s,token)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.bytes==4*p.downloads.commands
    doAssert decoderLength(s)==tokens+i+1
    profiles.add(%*{"step":i,"kernel_commands":p.kernels.commands,
      "scalar_bytes":p.downloads.bytes,"uploads":p.uploads.commands,
      "logical_allocations":p.allocations,"allocated_bytes":p.allocatedBytes})
    # Explicit observation only, outside measured scope.
    observations["token_" & $i]=toCpu(token)
    observations["logits_" & $i]=toCpu(logits)
    close(token)
  close(logits); close(s); close(m)
  trimBufferCache(ctx)
  doAssert deviceBytes(ctx)==0 and bufferCacheSnapshot(ctx).reservedBytes==0
  saveF32(output & ".safetensors",observations)
  let report = %*{"schema":"nimml-opencl-llama-reference/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,
    "device":info.name,"is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "cache_on":cacheOn,"steps":steps,"profiles":profiles,
    "outstanding_device_bytes":deviceBytes(ctx)}
  writeFile(output & ".json",$report)
finally: close(ctx)
shutdownPool()
