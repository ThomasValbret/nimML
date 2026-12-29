## Adaptateur GPT-2 HuggingFace → LanguageModelLayer (sous-ensemble qualifié).
## Voir docs/GPT2_ADAPTER.md pour versions supportées et restrictions.
import std/[json, os, tables]
import ../core/tensor
import ../nn/layers/sequence_common
import ../nn/transformer_ops
import ../nn/architectures/transformer/[blocks, models]
import ./[safetensors, hf_map]

type
  Gpt2Config* = object
    ## Sous-ensemble de `GPT2Config` / `GPT2LMHeadModel` supporté.
    vocabSize*: int
    nPositions*: int
    nEmbd*: int
    nLayer*: int
    nHead*: int
    layerNormEps*: float64
    activation*: string ## `gelu_new` (défaut) ; `gelu` rejeté (erf non câblé)
    tieWordEmbeddings*: bool

proc gpt2Config*(vocabSize, nPositions, nEmbd, nLayer, nHead: int;
                 layerNormEps = 1e-5; activation = "gelu_new";
                 tieWordEmbeddings = true): Gpt2Config =
  trCheck(vocabSize > 1 and nPositions > 0 and nEmbd > 0 and nLayer > 0 and
          nHead > 0 and nEmbd mod nHead == 0 and layerNormEps > 0 and
          layerNormEps < Inf and activation.len > 0, "gpt2 config")
  Gpt2Config(vocabSize: vocabSize, nPositions: nPositions, nEmbd: nEmbd,
             nLayer: nLayer, nHead: nHead, layerNormEps: layerNormEps,
             activation: activation, tieWordEmbeddings: tieWordEmbeddings)

proc validateGpt2Config*(c: Gpt2Config) =
  trCheck(c.vocabSize > 1 and c.nPositions > 0 and c.nEmbd > 0 and
          c.nLayer > 0 and c.nHead > 0 and c.nEmbd mod c.nHead == 0 and
          c.layerNormEps > 0 and c.layerNormEps < Inf, "gpt2 config fields")
  ## gelu_new = approximation tanh déjà utilisée par `ffGelu` / `saGelu`.
  trCheck(c.activation == "gelu_new",
          "gpt2: activation non supportée (attendu gelu_new): " & c.activation)

proc loadGpt2ConfigJson*(path: string): Gpt2Config =
  ## Lit un `config.json` HF GPT-2 (champs utilisés seulement).
  trCheck(fileExists(path), "gpt2 config missing: " & path)
  let root = parseJson(readFile(path))
  trCheck(root.kind == JObject, "gpt2 config object")
  if root.hasKey("model_type"):
    trCheck(root["model_type"].kind == JString and
            root["model_type"].getStr() == "gpt2", "model_type != gpt2")
  if root.hasKey("architectures") and root["architectures"].kind == JArray and
     root["architectures"].len > 0:
    let a0 = root["architectures"][0]
    trCheck(a0.kind == JString and a0.getStr() == "GPT2LMHeadModel",
            "architectures[0] != GPT2LMHeadModel")
  proc reqInt(key: string): int =
    trCheck(root.hasKey(key) and root[key].kind == JInt, "missing int " & key)
    let v = root[key].getBiggestInt()
    trCheck(v > 0 and v <= int64(high(int)), "int range " & key)
    int(v)
  let nPos =
    if root.hasKey("n_positions"): reqInt("n_positions")
    else: reqInt("n_ctx")
  let act =
    if root.hasKey("activation_function") and
       root["activation_function"].kind == JString:
      root["activation_function"].getStr()
    else: "gelu_new"
  let eps =
    if root.hasKey("layer_norm_epsilon"):
      trCheck(root["layer_norm_epsilon"].kind in {JFloat, JInt}, "ln eps")
      root["layer_norm_epsilon"].getFloat()
    else: 1e-5
  let tie =
    if root.hasKey("tie_word_embeddings") and
       root["tie_word_embeddings"].kind == JBool:
      root["tie_word_embeddings"].getBool()
    else: true
  result = gpt2Config(reqInt("vocab_size"), nPos, reqInt("n_embd"),
                      reqInt("n_layer"), reqInt("n_head"),
                      layerNormEps = eps, activation = act,
                      tieWordEmbeddings = tie)
  validateGpt2Config(result)
  # Do not silently import non-standard attention/MLP configurations
  # with the ordinary GPT-2 equations.
  for key in ["scale_attn_weights", "scale_attn_by_inverse_layer_idx",
              "reorder_and_upcast_attn", "add_cross_attention"]:
    if root.hasKey(key):
      trCheck(root[key].kind == JBool, "gpt2: invalid " & key)
      let expected = key == "scale_attn_weights"
      trCheck(root[key].getBool() == expected, "gpt2: unsupported " & key)
  if root.hasKey("n_inner") and root["n_inner"].kind != JNull:
    trCheck(result.nEmbd <= high(int) div 4 and root["n_inner"].kind == JInt and
            root["n_inner"].getBiggestInt() == int64(4 * result.nEmbd),
            "gpt2: n_inner must be 4*n_embd or null")

proc gpt2TransformerConfig*(c: Gpt2Config): TransformerConfig =
  ## GPT-2: pre-norm residual blocks, final ln_f, tanh GELU, learned positions.
  validateGpt2Config(c)
  trCheck(c.nEmbd <= high(int) div 4, "gpt2: MLP width overflow")
  var cfg = transformerConfig(c.nEmbd, c.nHead, 4 * c.nEmbd, causal = true)
  cfg.preNorm = true
  cfg.norm = snLayer
  cfg.ffn = ffGelu
  cfg.eps = c.layerNormEps
  cfg.dropout = 0.0
  cfg.ropeBase = 0.0
  result = cfg

proc buildGpt2LanguageModel*(c: Gpt2Config): LanguageModelLayer =
  ## Construit un LM aligné GPT-2 (pre-norm, positions apprises, tie optionnel).
  let cfg = gpt2TransformerConfig(c)
  languageModel(c.vocabSize, c.nPositions, c.nLayer, cfg, pos = pkLearned,
                tieEmbeddings = c.tieWordEmbeddings)

proc sliceCols*(src: Tensor; col0, colN: int): Tensor =
  ## Colonnes `[col0, colN)` d'une matrice contiguë `[rows, cols]`.
  trCheck(src != nil and src.shape.len == 2, "sliceCols rank")
  let rows = src.shape[0]
  let cols = src.shape[1]
  trCheck(col0 >= 0 and colN > col0 and colN <= cols, "sliceCols range")
  let outC = colN - col0
  result = empty([rows, outC])
  let sc = src.contiguous
  for r in 0..<rows:
    for c in 0..<outC:
      result.basePtr[r * outC + c] = sc.basePtr[r * cols + col0 + c]

proc sliceBias*(src: Tensor; i0, iEnd: int): Tensor =
  trCheck(src != nil and src.shape == @[src.numel], "sliceBias shape")
  trCheck(i0 >= 0 and iEnd > i0 and iEnd <= src.numel, "sliceBias range")
  result = empty([iEnd - i0])
  let sc = src.contiguous
  for i in i0..<iEnd:
    result.basePtr[i - i0] = sc.basePtr[i]

proc splitGpt2CAttn*(weight, bias: Tensor; d: int):
                    tuple[qw, kw, vw, qb, kb, vb: Tensor] =
  ## `c_attn.weight` `[d, 3d]` + biais `[3d]` → Q/K/V séparés.
  trCheck(d > 0 and weight != nil and bias != nil, "c_attn args")
  trCheck(weight.shape == @[d, 3 * d] and bias.shape == @[3 * d],
          "c_attn shapes")
  result.qw = sliceCols(weight, 0, d)
  result.kw = sliceCols(weight, d, 2 * d)
  result.vw = sliceCols(weight, 2 * d, 3 * d)
  result.qb = sliceBias(bias, 0, d)
  result.kb = sliceBias(bias, d, 2 * d)
  result.vb = sliceBias(bias, 2 * d, 3 * d)

proc putMapped(dst: var Table[string, Tensor]; external: Table[string, Tensor];
               srcKey, dstKey: string) =
  trCheck(external.hasKey(srcKey), "tenseur HF manquant: " & srcKey)
  trCheck(not dst.hasKey(dstKey), "clé cible dupliquée: " & dstKey)
  dst[dstKey] = external[srcKey]

proc remapGpt2Weights*(external: Table[string, Tensor]; depth, d: int):
                      Table[string, Tensor] =
  ## HF GPT-2 (`transformer.*` + `c_attn` fusionné) → clés nommées nimML.
  ## Ignore les clés inconnues. Exige les tenseurs structurels du backbone.
  trCheck(depth > 0 and d > 0, "remap dims")
  result = initTable[string, Tensor]()
  putMapped(result, external, "transformer.wte.weight", "model.embed.weight")
  putMapped(result, external, "transformer.wpe.weight", "model.pos.weight")
  putMapped(result, external, "transformer.ln_f.weight", "model.norm.weight")
  putMapped(result, external, "transformer.ln_f.bias", "model.norm.bias")

  for i in 0..<depth:
    let h = "transformer.h." & $i
    let b = "model.blocks." & $i
    putMapped(result, external, h & ".ln_1.weight", b & ".norm1.weight")
    putMapped(result, external, h & ".ln_1.bias", b & ".norm1.bias")
    putMapped(result, external, h & ".ln_2.weight", b & ".norm2.weight")
    putMapped(result, external, h & ".ln_2.bias", b & ".norm2.bias")
    let cw = h & ".attn.c_attn.weight"
    let cb = h & ".attn.c_attn.bias"
    trCheck(external.hasKey(cw) and external.hasKey(cb),
            "c_attn manquant couche " & $i)
    let parts = splitGpt2CAttn(external[cw], external[cb], d)
    result[b & ".attn.q.weight"] = parts.qw
    result[b & ".attn.k.weight"] = parts.kw
    result[b & ".attn.v.weight"] = parts.vw
    result[b & ".attn.q.bias"] = parts.qb
    result[b & ".attn.k.bias"] = parts.kb
    result[b & ".attn.v.bias"] = parts.vb
    putMapped(result, external, h & ".attn.c_proj.weight", b & ".attn.o.weight")
    putMapped(result, external, h & ".attn.c_proj.bias", b & ".attn.o.bias")
    putMapped(result, external, h & ".mlp.c_fc.weight", b & ".ff.up.weight")
    putMapped(result, external, h & ".mlp.c_fc.bias", b & ".ff.up.bias")
    putMapped(result, external, h & ".mlp.c_proj.weight", b & ".ff.down.weight")
    putMapped(result, external, h & ".mlp.c_proj.bias", b & ".ff.down.bias")

  if external.hasKey("lm_head.weight"):
    result["model.lm_head.weight"] = external["lm_head.weight"]
  if external.hasKey("lm_head.bias"):
    result["model.lm_head.bias"] = external["lm_head.bias"]

proc loadGpt2Weights*(m: LanguageModelLayer; tensors: Table[string, Tensor]) =
  ## Remap HF → nommé puis charge. Tie: `lm_head.weight` optionnel (sinon embed).
  trCheck(m != nil and m.backbone != nil, "nil language model")
  let depth = m.backbone.blocks.len
  let d = m.backbone.cfg.d
  trCheck(depth > 0 and d > 0, "empty gpt2 model")
  var named = remapGpt2Weights(tensors, depth, d)
  var live = languageModelNamedWeightViews(m)

  if m.tiedEmbeddings:
    if named.hasKey("model.lm_head.weight"):
      ## Optionnel: vérifier cohérence avec wte puis écarter (poids partagé).
      let headW = named["model.lm_head.weight"]
      let embW = named["model.embed.weight"]
      trCheck(headW.shape == embW.shape, "tied lm_head/embed shape")
      for i in 0..<headW.numel:
        trCheck(headW.basePtr[i] == embW.basePtr[i],
                "tied lm_head.weight != wte")
      named.del("model.lm_head.weight")
    if not named.hasKey("model.lm_head.bias"):
      named["model.lm_head.bias"] = zeros([m.backbone.embedding.vocab])
  else:
    trCheck(named.hasKey("model.lm_head.weight"), "lm_head.weight requis (untied)")
    # GPT2's fused attention/MLP use Conv1D [in,out], but the untied
    # vocabulary head is torch.nn.Linear [vocab,d], not Conv1D.
    let externalHead = named["model.lm_head.weight"]
    trCheck(externalHead.shape == @[m.backbone.embedding.vocab,d],
            "gpt2: untied lm_head.weight must have shape [vocab,d]")
    named["model.lm_head.weight"] = externalHead.transpose.contiguous
    if not named.hasKey("model.lm_head.bias"):
      named["model.lm_head.bias"] = zeros([m.backbone.embedding.vocab])

  var filtered = initTable[string, Tensor]()
  for k, _ in live:
    trCheck(named.hasKey(k), "tenseur nommé manquant après remap GPT-2: " & k)
    filtered[k] = named[k]
  loadLanguageModelNamed(m, filtered)

proc loadGpt2FromPath*(m: LanguageModelLayer; path: string;
                       maxBytes = 256 * 1024 * 1024;
                       maxHeader = 4 * 1024 * 1024) =
  ## Charge un fichier / index / dossier safetensors au format poids GPT-2 HF.
  loadGpt2Weights(m, loadF32Path(path, maxBytes = maxBytes, maxHeader = maxHeader))

proc loadGpt2LanguageModel*(configPath, weightsPath: string;
                            maxBytes = 256 * 1024 * 1024;
                            maxHeader = 4 * 1024 * 1024): LanguageModelLayer =
  ## `config.json` + poids safetensors → LM prêt (eval à charge de l'appelant).
  let c = loadGpt2ConfigJson(configPath)
  result = buildGpt2LanguageModel(c)
  loadGpt2FromPath(result, weightsPath, maxBytes = maxBytes, maxHeader = maxHeader)
