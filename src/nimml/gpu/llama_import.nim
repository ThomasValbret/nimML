## Strict local HF Llama -> immutable resident decoder. No CPU LM allocation,
## pickle, custom code, network access, quantization or sharded path dispatch.
import std/[json,os,tables,math,strutils]
import ../core/tensor
import ../io/[llama,safetensors]
import ./opencl

proc importerRequire(ok: bool; msg: string) =
  if not ok: raise newException(OpenClError,"OpenCL Llama: " & msg)

proc strictLlamaConfig(path: string): LlamaConfig =
  importerRequire(fileExists(path),"config.json missing")
  let size=getFileSize(path)
  importerRequire(size>0 and size<=1024*1024,"config.json exceeds 1 MiB or is empty")
  let raw=readFile(path)
  importerRequire(raw.len==int(size),"config.json size changed")
  let root=parseJson(raw)
  importerRequire(root.kind==JObject,"expected config object")
  # Explicit allowlist of the architecture and ordinary HF metadata fields
  # emitted by supported Transformers LlamaConfig. Unknown fields fail closed.
  const allowed=["model_type","architectures","vocab_size","hidden_size",
    "intermediate_size","num_hidden_layers","num_attention_heads",
    "num_key_value_heads","max_position_embeddings","rms_norm_eps","rope_theta",
    "hidden_act","tie_word_embeddings","attention_bias","mlp_bias",
    "attention_dropout","rope_scaling","head_dim","pretraining_tp",
    "initializer_range","use_cache","bos_token_id","eos_token_id","pad_token_id",
    "torch_dtype","dtype","transformers_version","_name_or_path","name_or_path",
    "return_dict","output_hidden_states","output_attentions","is_decoder",
    "is_encoder_decoder","add_cross_attention","tie_encoder_decoder",
    "torchscript","use_bfloat16","tokenizer_class","id2label","label2id",
    "problem_type","finetuning_task","task_specific_params",
    "sliding_window","use_sliding_window","partial_rotary_factor",
    "rope_parameters","quantization_config","auto_map","_attn_implementation"]
  for key,_ in root:
    importerRequire(key in allowed,"unsupported config field: " & key)
  importerRequire(root.hasKey("model_type") and root["model_type"].kind==JString and
    root["model_type"].getStr()=="llama","requires model_type=llama")
  if root.hasKey("architectures"):
    let a=root["architectures"]
    importerRequire(a.kind==JArray and a.len==1 and a[0].kind==JString and
      a[0].getStr()=="LlamaForCausalLM","requires LlamaForCausalLM architecture")
  for key in ["attention_bias","mlp_bias","is_encoder_decoder","add_cross_attention",
              "tie_encoder_decoder","use_sliding_window","torchscript"]:
    if root.hasKey(key):
      importerRequire(root[key].kind==JBool and not root[key].getBool(),
        "unsupported enabled flag: " & key)
  for key in ["rope_scaling","rope_parameters","sliding_window","quantization_config","auto_map"]:
    if root.hasKey(key):
      importerRequire(root[key].kind==JNull,"unsupported non-null field: " & key)
  for key in ["hidden_act"]:
    if root.hasKey(key): importerRequire(root[key].kind==JString,"invalid " & key)
  if root.hasKey("tie_word_embeddings"):
    importerRequire(root["tie_word_embeddings"].kind==JBool,"invalid tie_word_embeddings")
  if root.hasKey("pretraining_tp"):
    importerRequire(root["pretraining_tp"].kind==JInt and root["pretraining_tp"].getInt()==1,
      "pretraining_tp must be 1")
  if root.hasKey("partial_rotary_factor"):
    importerRequire(root["partial_rotary_factor"].kind in {JFloat,JInt} and
      root["partial_rotary_factor"].getFloat()==1.0,"requires full-head RoPE")
  if root.hasKey("attention_dropout"):
    importerRequire(root["attention_dropout"].kind in {JFloat,JInt} and
      root["attention_dropout"].getFloat()>=0 and root["attention_dropout"].getFloat()<1,
      "invalid attention dropout")
  result=parseLlamaConfig(root)
  if root.hasKey("head_dim"):
    importerRequire(root["head_dim"].kind==JInt and
      root["head_dim"].getBiggestInt()==int64(result.hiddenSize div result.numAttentionHeads),
      "explicit head_dim must match hidden_size / num_attention_heads")
  # Inference ignores training-only dropout and generation metadata.
  importerRequire(result.numHiddenLayers<=10_000,"too many decoder layers")

proc expectedWeights(c: LlamaConfig; config: OpenClDecoderConfig;
                     maxDecodedBytes: int):
    tuple[required,optional: Table[string,seq[int]]] =
  importerRequire(maxDecodedBytes>0,"invalid decoded payload budget")
  result.required=initTable[string,seq[int]]()
  result.optional=initTable[string,seq[int]]()
  let d=config.modelDim
  let k=config.kvHeads*(d div config.queryHeads)
  let f=config.hiddenDim
  let v=config.vocabSize
  var left=maxDecodedBytes
  # Reserve minimum required on-disk decoded payload before header parsing.
  # Each multiply is bounded by the remaining byte budget, not machine int.
  template addRequired(name: string; dims: seq[int]) =
    block:
      var n=1
      for dim in dims:
        importerRequire(dim>0 and n<=left div 4 div dim,"decoded weights exceed budget")
        n*=dim
      left-=4*n
      result.required[name]=dims
  addRequired("model.embed_tokens.weight",@[v,d])
  addRequired("model.norm.weight",@[d])
  if c.tieWordEmbeddings: result.optional["lm_head.weight"]= @[v,d]
  else: addRequired("lm_head.weight",@[v,d])
  for i in 0..<c.numHiddenLayers:
    let p="model.layers." & $i
    addRequired(p & ".input_layernorm.weight",@[d])
    addRequired(p & ".post_attention_layernorm.weight",@[d])
    addRequired(p & ".self_attn.q_proj.weight",@[d,d])
    addRequired(p & ".self_attn.k_proj.weight",@[k,d])
    addRequired(p & ".self_attn.v_proj.weight",@[k,d])
    addRequired(p & ".self_attn.o_proj.weight",@[d,d])
    addRequired(p & ".mlp.gate_proj.weight",@[f,d])
    addRequired(p & ".mlp.up_proj.weight",@[f,d])
    addRequired(p & ".mlp.down_proj.weight",@[d,f])

proc mappedWeights(c: LlamaConfig; external: Table[string,Tensor]): OpenClDecoderWeights =
  # Reuse the CPU adapter's canonical transpose and name mapping. Unlike
  # loadLlamaWeights, do not instantiate CPU layers or synthesize biases.
  for name,t in external:
    for i in 0..<t.numel:
      if classify(t.basePtr[i]) in {fcNan,fcInf,fcNegInf}:
        raise newException(OpenClNumericalError,"Nonfinite Llama weight: " & name)
  let emb=external["model.embed_tokens.weight"]
  if c.tieWordEmbeddings and external.hasKey("lm_head.weight"):
    let head=external["lm_head.weight"]
    for i in 0..<emb.numel:
      importerRequire(head.basePtr[i]==emb.basePtr[i],"tied lm_head.weight differs from embedding")
  let mapped=remapLlamaWeights(external,c.numHiddenLayers)
  result.embedding=mapped["model.embed.weight"]
  result.finalNorm=mapped["model.norm.weight"]
  result.lmHead=if c.tieWordEmbeddings and not mapped.hasKey("model.lm_head.weight"):
                  transposeWeight(emb)
                else: mapped["model.lm_head.weight"]
  for i in 0..<c.numHiddenLayers:
    let p="model.blocks." & $i
    result.layers.add(OpenClDecoderLayerWeights(
      norm1:mapped[p & ".norm1.weight"],norm2:mapped[p & ".norm2.weight"],
      wq:mapped[p & ".attn.q.weight"],wk:mapped[p & ".attn.k.weight"],
      wv:mapped[p & ".attn.v.weight"],wo:mapped[p & ".attn.o.weight"],
      gate:mapped[p & ".ff.gate.weight"],up:mapped[p & ".ff.up.weight"],
      down:mapped[p & ".ff.down.weight"]))

proc loadOpenClLlama*(ctx: OpenClContext; configPath,weightsPath: string;
    maxBytes=256*1024*1024; maxHeader=4*1024*1024;
    maxDecodedBytes=512*1024*1024; maxPositions=0;
    maxRopeTableBytes=64*1024*1024): OpenClDecoder =
  ## Trusted immutable local single-file HF checkpoint. FP16/BF16 decoded to
  ## FP32, no quantized compute. Bounds apply to file, header, decoded source
  ## payload and RoPE table separately, not full host RSS or transpose copies.
  ## maxPositions=0 uses the config; positive values may only reduce it.
  importerRequire(not isClosed(ctx),"context nil or closed")
  importerRequire(weightsPath.endsWith(".safetensors") and fileExists(weightsPath),
    "requires one local .safetensors file (no index, pickle or URL)")
  let c=strictLlamaConfig(configPath)
  importerRequire(maxPositions>=0 and maxPositions<=c.maxPositionEmbeddings,
    "position override must not extend model context")
  let positions=if maxPositions==0: c.maxPositionEmbeddings else: maxPositions
  let config=openClDecoderConfig(c.hiddenSize,c.numAttentionHeads,c.numKeyValueHeads,
    c.intermediateSize,c.vocabSize,positions,epsilon=float32(c.rmsNormEps),ropeBase=c.ropeTheta)
  let hd=config.modelDim div config.queryHeads
  importerRequire(maxRopeTableBytes>0 and positions<=maxRopeTableBytes div 4 div hd,
    "RoPE table exceeds host budget")
  let schema=expectedWeights(c,config,maxDecodedBytes)
  let external=loadF32Checked(weightsPath,schema.required,schema.optional,
    maxBytes=maxBytes,maxHeader=maxHeader,maxDecodedBytes=maxDecodedBytes)
  let weights=mappedWeights(c,external)
  newOpenClDecoder(ctx,config,weights,maxRopeTableBytes=maxRopeTableBytes)

proc loadOpenClLlama*(ctx: OpenClContext; directory: string;
    maxBytes=256*1024*1024; maxHeader=4*1024*1024;
    maxDecodedBytes=512*1024*1024; maxPositions=0;
    maxRopeTableBytes=64*1024*1024): OpenClDecoder =
  ## Explicit directory convention; no arbitrary directory scan or shard lookup.
  importerRequire(dirExists(directory),"local model directory missing")
  loadOpenClLlama(ctx,directory / "config.json",directory / "model.safetensors",
    maxBytes=maxBytes,maxHeader=maxHeader,maxDecodedBytes=maxDecodedBytes,
    maxPositions=maxPositions,maxRopeTableBytes=maxRopeTableBytes)
