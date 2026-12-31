## Adaptateur Llama-like HuggingFace → LanguageModelLayer (sous-ensemble qualifié).
## Voir docs/LLAMA_ADAPTER.md pour versions supportées et restrictions.
import std/[json, os, strutils, tables]
import ../core/tensor
import ../nn/layers/[sequence_common, rope]
import ../nn/transformer_ops
import ../nn/architectures/transformer/[blocks, models]
import ./[safetensors, hf_map]

type
  LlamaConfig* = object
    ## Sous-ensemble de `LlamaConfig` / `LlamaForCausalLM` supporté.
    vocabSize*: int
    hiddenSize*: int
    intermediateSize*: int
    numHiddenLayers*: int
    numAttentionHeads*: int
    numKeyValueHeads*: int
    maxPositionEmbeddings*: int
    rmsNormEps*: float64
    ropeTheta*: float64
    hiddenAct*: string ## `silu` uniquement
    tieWordEmbeddings*: bool

proc llamaConfig*(vocabSize, hiddenSize, intermediateSize, numHiddenLayers,
                  numAttentionHeads: int; numKeyValueHeads = 0;
                  maxPositionEmbeddings = 2048; rmsNormEps = 1e-6;
                  ropeTheta = 10000.0; hiddenAct = "silu";
                  tieWordEmbeddings = false): LlamaConfig =
  let kv = if numKeyValueHeads == 0: numAttentionHeads else: numKeyValueHeads
  trCheck(vocabSize > 1 and hiddenSize > 0 and intermediateSize > 0 and
          numHiddenLayers > 0 and numAttentionHeads > 0 and kv > 0 and
          maxPositionEmbeddings > 0 and rmsNormEps > 0 and rmsNormEps < Inf and
          ropeTheta > 1.0 and ropeTheta < Inf and hiddenAct.len > 0 and
          hiddenSize mod numAttentionHeads == 0 and
          numAttentionHeads mod kv == 0, "llama config")
  LlamaConfig(vocabSize: vocabSize, hiddenSize: hiddenSize,
              intermediateSize: intermediateSize,
              numHiddenLayers: numHiddenLayers,
              numAttentionHeads: numAttentionHeads,
              numKeyValueHeads: kv,
              maxPositionEmbeddings: maxPositionEmbeddings,
              rmsNormEps: rmsNormEps, ropeTheta: ropeTheta,
              hiddenAct: hiddenAct, tieWordEmbeddings: tieWordEmbeddings)

proc validateLlamaConfig*(c: LlamaConfig) =
  trCheck(c.vocabSize > 1 and c.hiddenSize > 0 and c.intermediateSize > 0 and
          c.numHiddenLayers > 0 and c.numAttentionHeads > 0 and
          c.numKeyValueHeads > 0 and c.maxPositionEmbeddings > 0 and
          c.rmsNormEps > 0 and c.rmsNormEps < Inf and
          c.ropeTheta > 1.0 and c.ropeTheta < Inf and
          c.hiddenSize mod c.numAttentionHeads == 0 and
          c.numAttentionHeads mod c.numKeyValueHeads == 0, "llama config fields")
  let dh = c.hiddenSize div c.numAttentionHeads
  trCheck(dh mod 2 == 0, "llama: head dim doit être pair (RoPE)")
  trCheck(c.hiddenAct == "silu",
          "llama: hidden_act non supporté (attendu silu): " & c.hiddenAct)

proc rejectRopeScaling(node: JsonNode) =
  ## `rope_scaling` absent ou JSON null uniquement.
  if node == nil: return
  if node.kind == JNull: return
  raise newException(ValueError,
    "llama: rope_scaling non supporté (attendu null/absent)")

proc parseLlamaConfig*(root: JsonNode): LlamaConfig =
  ## Shared CPU/GPU config conversion. The GPU adapter applies its own
  ## stricter supported-field validation before calling this parser.
  trCheck(root != nil and root.kind == JObject, "llama config object")
  if root.hasKey("model_type"):
    trCheck(root["model_type"].kind == JString and
            root["model_type"].getStr() == "llama", "model_type != llama")
  if root.hasKey("architectures") and root["architectures"].kind == JArray and
     root["architectures"].len > 0:
    let a0 = root["architectures"][0]
    trCheck(a0.kind == JString and a0.getStr() == "LlamaForCausalLM",
            "architectures[0] != LlamaForCausalLM")
  if root.hasKey("attention_bias"):
    trCheck(root["attention_bias"].kind == JBool, "attention_bias type")
    trCheck(not root["attention_bias"].getBool(),
            "llama: attention_bias=true non supporté")
  if root.hasKey("rope_scaling"):
    rejectRopeScaling(root["rope_scaling"])

  proc reqInt(key: string): int =
    trCheck(root.hasKey(key) and root[key].kind == JInt, "missing int " & key)
    let v = root[key].getBiggestInt()
    trCheck(v > 0 and v <= int64(high(int)), "int range " & key)
    int(v)

  let act =
    if root.hasKey("hidden_act") and root["hidden_act"].kind == JString:
      root["hidden_act"].getStr()
    else: "silu"
  let eps =
    if root.hasKey("rms_norm_eps"):
      trCheck(root["rms_norm_eps"].kind in {JFloat, JInt}, "rms eps")
      root["rms_norm_eps"].getFloat()
    else: 1e-6
  let theta =
    if root.hasKey("rope_theta"):
      trCheck(root["rope_theta"].kind in {JFloat, JInt}, "rope_theta")
      root["rope_theta"].getFloat()
    else: 10000.0
  let tie =
    if root.hasKey("tie_word_embeddings") and
       root["tie_word_embeddings"].kind == JBool:
      root["tie_word_embeddings"].getBool()
    else: false
  let kv =
    if root.hasKey("num_key_value_heads"): reqInt("num_key_value_heads")
    else: reqInt("num_attention_heads")
  result = llamaConfig(reqInt("vocab_size"), reqInt("hidden_size"),
                       reqInt("intermediate_size"), reqInt("num_hidden_layers"),
                       reqInt("num_attention_heads"),
                       numKeyValueHeads = kv,
                       maxPositionEmbeddings = reqInt("max_position_embeddings"),
                       rmsNormEps = eps, ropeTheta = theta, hiddenAct = act,
                       tieWordEmbeddings = tie)
  validateLlamaConfig(result)

proc loadLlamaConfigJson*(path: string): LlamaConfig =
  ## Lit un `config.json` HF Llama (champs utilisés seulement).
  trCheck(fileExists(path), "llama config missing: " & path)
  parseLlamaConfig(parseJson(readFile(path)))

proc llamaTransformerConfig*(c: LlamaConfig): TransformerConfig =
  ## Config blocs : pre-norm Llama, RMSNorm, SwiGLU, RoPE NeoX, GQA.
  validateLlamaConfig(c)
  var cfg = transformerConfig(c.hiddenSize, c.numAttentionHeads,
                              c.intermediateSize, causal = true)
  cfg.kvHeads = c.numKeyValueHeads
  cfg.preNorm = true
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.eps = c.rmsNormEps
  cfg.dropout = 0.0
  cfg.rope = ropeConfig(c.ropeTheta, layout = rlRotateHalf)
  cfg.ropeBase = c.ropeTheta
  result = cfg

proc buildLlamaLanguageModel*(c: LlamaConfig): LanguageModelLayer =
  ## Construit un LM aligné Llama (pre-norm, RoPE, pas de positions apprises).
  let cfg = llamaTransformerConfig(c)
  languageModel(c.vocabSize, c.maxPositionEmbeddings, c.numHiddenLayers, cfg,
                pos = pkNone, tieEmbeddings = c.tieWordEmbeddings)

proc transposeWeight*(w: Tensor): Tensor =
  ## HF `nn.Linear` `[out, in]` → SeqLinear `[in, out]`.
  trCheck(w != nil and w.shape.len == 2, "transposeWeight rank")
  result = w.transpose.contiguous

proc putMapped(dst: var Table[string, Tensor]; external: Table[string, Tensor];
               srcKey, dstKey: string; transpose = false) =
  trCheck(external.hasKey(srcKey), "tenseur HF manquant: " & srcKey)
  trCheck(not dst.hasKey(dstKey), "clé cible dupliquée: " & dstKey)
  if transpose:
    dst[dstKey] = transposeWeight(external[srcKey])
  else:
    dst[dstKey] = external[srcKey]

proc llamaLikeNameMap*(depth: int): HfNameMap =
  ## Aliases HF Llama → clés nimML **après** transpose des Linear (doc / export).
  ## L'import runtime passe par `remapLlamaWeights` (transpose + biais zéro).
  result = hfNameMap()
  result.addAlias("model.embed_tokens.weight", "model.embed.weight")
  for i in 0..<depth:
    let h = "model.layers." & $i
    let b = "model.blocks." & $i
    result.addAlias(h & ".input_layernorm.weight", b & ".norm1.weight")
    result.addAlias(h & ".post_attention_layernorm.weight", b & ".norm2.weight")
    result.addAlias(h & ".self_attn.q_proj.weight", b & ".attn.q.weight")
    result.addAlias(h & ".self_attn.k_proj.weight", b & ".attn.k.weight")
    result.addAlias(h & ".self_attn.v_proj.weight", b & ".attn.v.weight")
    result.addAlias(h & ".self_attn.o_proj.weight", b & ".attn.o.weight")
    result.addAlias(h & ".mlp.gate_proj.weight", b & ".ff.gate.weight")
    result.addAlias(h & ".mlp.up_proj.weight", b & ".ff.up.weight")
    result.addAlias(h & ".mlp.down_proj.weight", b & ".ff.down.weight")
  result.addAlias("model.norm.weight", "model.norm.weight")
  result.addAlias("lm_head.weight", "model.lm_head.weight")

proc remapLlamaWeights*(external: Table[string, Tensor]; depth: int):
                       Table[string, Tensor] =
  ## HF Llama (Linear `[out,in]`) → clés nommées nimML (`[in,out]` + RMSNorm).
  trCheck(depth > 0, "remap depth")
  result = initTable[string, Tensor]()
  putMapped(result, external, "model.embed_tokens.weight", "model.embed.weight")
  putMapped(result, external, "model.norm.weight", "model.norm.weight")
  for i in 0..<depth:
    let h = "model.layers." & $i
    let b = "model.blocks." & $i
    putMapped(result, external, h & ".input_layernorm.weight",
              b & ".norm1.weight")
    putMapped(result, external, h & ".post_attention_layernorm.weight",
              b & ".norm2.weight")
    putMapped(result, external, h & ".self_attn.q_proj.weight",
              b & ".attn.q.weight", transpose = true)
    putMapped(result, external, h & ".self_attn.k_proj.weight",
              b & ".attn.k.weight", transpose = true)
    putMapped(result, external, h & ".self_attn.v_proj.weight",
              b & ".attn.v.weight", transpose = true)
    putMapped(result, external, h & ".self_attn.o_proj.weight",
              b & ".attn.o.weight", transpose = true)
    putMapped(result, external, h & ".mlp.gate_proj.weight",
              b & ".ff.gate.weight", transpose = true)
    putMapped(result, external, h & ".mlp.up_proj.weight",
              b & ".ff.up.weight", transpose = true)
    putMapped(result, external, h & ".mlp.down_proj.weight",
              b & ".ff.down.weight", transpose = true)
  if external.hasKey("lm_head.weight"):
    result["model.lm_head.weight"] = transposeWeight(external["lm_head.weight"])

proc loadLlamaWeights*(m: LanguageModelLayer; tensors: Table[string, Tensor]) =
  ## Remap HF → nommé, biais manquants à 0, puis charge.
  trCheck(m != nil and m.backbone != nil, "nil language model")
  let depth = m.backbone.blocks.len
  trCheck(depth > 0, "empty llama model")
  var named = remapLlamaWeights(tensors, depth)
  var live = languageModelNamedWeightViews(m)

  if m.tiedEmbeddings:
    if named.hasKey("model.lm_head.weight"):
      ## Remap a transposé HF [V,d] → [d,V] ; comparer à embed via re-transpose.
      let headW = named["model.lm_head.weight"]
      let embW = named["model.embed.weight"]
      trCheck(headW.shape.len == 2 and embW.shape.len == 2 and
              headW.shape[0] == embW.shape[1] and
              headW.shape[1] == embW.shape[0], "tied lm_head/embed shape")
      let back = transposeWeight(headW)
      for i in 0..<embW.numel:
        trCheck(back.basePtr[i] == embW.basePtr[i],
                "tied lm_head.weight != embed_tokens")
      named.del("model.lm_head.weight")
  else:
    trCheck(named.hasKey("model.lm_head.weight"),
            "lm_head.weight requis (untied)")

  ## SeqLinear / tied head : biais absents du checkpoint Llama → zéros.
  for k, p in live:
    if k.endsWith(".bias") and not named.hasKey(k):
      named[k] = zeros(p.shape)

  var filtered = initTable[string, Tensor]()
  for k, _ in live:
    trCheck(named.hasKey(k), "tenseur nommé manquant après remap Llama: " & k)
    filtered[k] = named[k]
  loadLanguageModelNamed(m, filtered)

proc loadLlamaFromPath*(m: LanguageModelLayer; path: string;
                        maxBytes = 256 * 1024 * 1024;
                        maxHeader = 4 * 1024 * 1024) =
  ## Charge un fichier / index / dossier safetensors au format poids Llama HF.
  loadLlamaWeights(m, loadF32Path(path, maxBytes = maxBytes, maxHeader = maxHeader))

proc loadLlamaLanguageModel*(configPath, weightsPath: string;
                             maxBytes = 256 * 1024 * 1024;
                             maxHeader = 4 * 1024 * 1024): LanguageModelLayer =
  ## `config.json` + poids safetensors → LM prêt (eval à charge de l'appelant).
  let c = loadLlamaConfigJson(configPath)
  result = buildLlamaLanguageModel(c)
  loadLlamaFromPath(result, weightsPath, maxBytes = maxBytes, maxHeader = maxHeader)
