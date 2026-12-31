## Local trusted SafeTensors import and resident greedy selection contracts.
import std/[json,os,tables,math,tempfiles]
import nimml
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except CatchableError: failed=true
    doAssert failed

proc fixture(shape: openArray[int]; salt=0): Tensor =
  result=empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i]=float32((i*7+salt) mod 29-14)/32'f32

proc weights(tied: bool): Table[string,Tensor] =
  result=initTable[string,Tensor]()
  result["model.embed_tokens.weight"]=fixture([13,8],1)
  result["model.norm.weight"]=ones([8])
  if not tied: result["lm_head.weight"]=fixture([13,8],3)
  for i in 0..<2:
    let p="model.layers." & $i
    result[p & ".input_layernorm.weight"]=ones([8])
    result[p & ".post_attention_layernorm.weight"]=ones([8])
    result[p & ".self_attn.q_proj.weight"]=fixture([8,8],i+4)
    result[p & ".self_attn.k_proj.weight"]=fixture([4,8],i+5)
    result[p & ".self_attn.v_proj.weight"]=fixture([4,8],i+6)
    result[p & ".self_attn.o_proj.weight"]=fixture([8,8],i+7)
    result[p & ".mlp.gate_proj.weight"]=fixture([11,8],i+8)
    result[p & ".mlp.up_proj.weight"]=fixture([11,8],i+9)
    result[p & ".mlp.down_proj.weight"]=fixture([8,11],i+10)

proc config(tied: bool): JsonNode =
  %*{"model_type":"llama","architectures":["LlamaForCausalLM"],
    "vocab_size":13,"hidden_size":8,"intermediate_size":11,
    "num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,
    "max_position_embeddings":16,"head_dim":4,"rms_norm_eps":1e-6,
    "rope_theta":10000.0,"hidden_act":"silu","tie_word_embeddings":tied,
    "attention_bias":false,"mlp_bias":false,"rope_scaling":nil,
    "attention_dropout":0.0,"pretraining_tp":1}

proc check(a,b: Tensor; tol=5e-4) =
  doAssert a.shape==b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    let x=float64(ac.basePtr[i])
    let y=float64(bc.basePtr[i])
    doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(x-y)<=tol*(1.0+abs(y)), $i & ": " & $x & " vs " & $y

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=8*1024*1024)
let dir=createTempDir("nimml-opencl-llama-","")
let cfgPath=dir / "config.json"
let weightPath=dir / "model.safetensors"
var cases=0
try:
  for tied in [false,true]:
    let c=config(tied)
    var w=weights(tied)
    writeFile(cfgPath,$c)
    saveF32(weightPath,w)
    let cpu=loadLlamaLanguageModel(cfgPath,weightPath)
    cpu.training=false
    let ids=empty([2,4])
    for i in 0..<ids.numel: ids.basePtr[i]=float32(i+1)
    let reference=forward(cpu,ids)
    let m=loadOpenClLlama(ctx,dir,maxPositions=8)
    doAssert decoderConfig(m).maxPositions==8 and decoderLayerCount(m)==2
    let full=predict(m,ids)
    check(full,reference)
    let s=newOpenClDecoderSession(m,2,8)
    for i in 0..<2:
      let x=toDevice(ctx,ids.slice(1,2*i,2*i+2))
      let y=decode(s,x)
      check(toCpu(y),reference.slice(1,2*i,2*i+2))
      let next=greedyNextTokens(y)
      let h=toCpu(next)
      let yc=toCpu(y)
      for b in 0..<2:
        var best=0
        for j in 1..<13:
          if yc.basePtr[(b*2+1)*13+j]>yc.basePtr[(b*2+1)*13+best]: best=j
        doAssert h.basePtr[b]==float32(best)
      close(next); close(y); close(x)
    close(s); close(m)
    doAssert deviceBytes(ctx)==0
    inc cases
    if tied:
      # Explicit redundant head is accepted only if it matches embedding.
      w["lm_head.weight"]=w["model.embed_tokens.weight"].contiguous
      saveF32(weightPath,w)
      let duplicate=loadOpenClLlama(ctx,cfgPath,weightPath)
      check(predict(duplicate,ids),reference)
      close(duplicate)
      w["lm_head.weight"]=zeros([13,8])
      saveF32(weightPath,w)
      resetProfile(ctx)
      rejected: discard loadOpenClLlama(ctx,dir)
      doAssert profileSnapshot(ctx).allocations==0 and deviceBytes(ctx)==0
      inc cases

  block schemaAndConfigRejection:
    let c=config(false)
    var w=weights(false)
    writeFile(cfgPath,$c)
    saveF32(weightPath,w)
    resetProfile(ctx)
    rejected: discard loadOpenClLlama(ctx,dir,maxBytes=8)
    rejected: discard loadOpenClLlama(ctx,dir,maxHeader=8)
    rejected: discard loadOpenClLlama(ctx,dir,maxDecodedBytes=4)
    rejected: discard loadOpenClLlama(ctx,dir,maxPositions=17)
    rejected: discard loadOpenClLlama(ctx,dir,maxRopeTableBytes=4)
    rejected: discard loadOpenClLlama(ctx,cfgPath,dir / "model.safetensors.index.json")
    for (field,bad) in [("model_type",% "mistral"),("architectures",%*["Other"]),
        ("attention_bias",% true),("mlp_bias",% true),("head_dim",% 2),
        ("pretraining_tp",% 2),("rope_scaling",%*{"factor":2}),
        ("partial_rotary_factor",% 0.5),("sliding_window",% 16),
        ("quantization_config",%*{}),("auto_map",%*{}),
        ("hidden_act",% "gelu"),("tie_word_embeddings",% "true"),
        ("num_hidden_layers",% 10001),("unknown_arch_flag",% true)]:
      let badConfig=parseJson($c)
      badConfig[field]=bad
      writeFile(cfgPath,$badConfig)
      rejected: discard loadOpenClLlama(ctx,dir)
      inc cases
    writeFile(cfgPath,$c)
    let key="model.layers.1.self_attn.k_proj.weight"
    let original=w[key]
    w.del(key)
    saveF32(weightPath,w)
    rejected: discard loadOpenClLlama(ctx,dir)
    w[key]=zeros([8,4])
    saveF32(weightPath,w)
    rejected: discard loadOpenClLlama(ctx,dir)
    w[key]=original
    w["model.layers.0.self_attn.q_proj.bias"]=zeros([8])
    saveF32(weightPath,w)
    rejected: discard loadOpenClLlama(ctx,dir)
    w.del("model.layers.0.self_attn.q_proj.bias")
    w["model.norm.weight"]=full([8],NaN.float32)
    saveF32(weightPath,w)
    rejected: discard loadOpenClLlama(ctx,dir)
    w["model.norm.weight"]=ones([8])
    w.del("lm_head.weight")
    saveF32(weightPath,w)
    rejected: discard loadOpenClLlama(ctx,dir)
    doAssert profileSnapshot(ctx).allocations==0 and deviceBytes(ctx)==0
    inc cases

  block importMemoryFailure:
    writeFile(cfgPath,$config(false))
    saveF32(weightPath,weights(false))
    let small=newOpenClContext(deviceKind=kind,memoryLimit=512)
    try:
      rejected: discard loadOpenClLlama(small,dir)
      doAssert deviceBytes(small)==0
    finally: close(small)
    inc cases

  block greedy:
    # Earlier time rows are ignored, including their nonfinite coefficients.
    let host=full([2,2,5],NaN.float32)
    for j in 0..<5:
      host.basePtr[5+j]= -10'f32
      host.basePtr[15+j]=float32(j)
    host.basePtr[6]=3; host.basePtr[8]=3
    let x=toDevice(ctx,host)
    resetProfile(ctx)
    let y=greedyNextTokens(x)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.commands==1 and p.downloads.bytes==4
    let h=toCpu(y)
    doAssert h.shape == @[2,1] and h.basePtr[0]==1 and h.basePtr[1]==4
    close(y); close(x)
    host.basePtr[7]=Inf.float32
    let bad=toDevice(ctx,host)
    let rank2=toDevice(ctx,zeros([2,5]))
    let emptyRow=toDevice(ctx,zeros([2,0,5]))
    let used=deviceBytes(ctx)
    rejected: discard greedyNextTokens(bad)
    rejected: discard greedyNextTokens(rank2)
    rejected: discard greedyNextTokens(emptyRow)
    doAssert deviceBytes(ctx)==used
    close(bad); close(rank2); close(emptyRow)
    inc cases

  doAssert deviceBytes(ctx)==0
  let info=ctx.deviceInfo
  let report = %*{"schema":"nimml-opencl-llama-import/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "outstanding_device_bytes":deviceBytes(ctx)}
  let path=getEnv("NIMML_OPENCL_LLAMA_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL Llama import: ",cases," groups; hardware GPU: ",info.isGpu
finally:
  close(ctx)
  removeDir(dir)
shutdownPool()
