## PR1 — SafeTensors shards + import GPT-2 (c_attn) → LanguageModel.
import std/[math, os, tables, json]
import nimml

setGlobalSeed(21)

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    result = max(result, abs(float64(a.basePtr[i]) - float64(b.basePtr[i])))

proc fillPattern(t: Tensor; scale = 0.01) =
  for i in 0..<t.numel:
    t.basePtr[i] = Scalar(scale * sin(float64(i + 3) * 0.37))

proc idsTensor(n: int; vocab: int): Tensor =
  result = empty([1, n])
  for i in 0..<n: result.basePtr[i] = Scalar((i mod (vocab - 1)) + 1)

block c_attn_split_shapes:
  let d = 4
  let w = empty([d, 3 * d])
  let b = empty([3 * d])
  fillPattern(w, 0.02)
  fillPattern(b, 0.01)
  let p = splitGpt2CAttn(w, b, d)
  doAssert p.qw.shape == @[d, d]
  doAssert p.kw.shape == @[d, d]
  doAssert p.vw.shape == @[d, d]
  doAssert p.qb.shape == @[d]
  doAssert p.vb.basePtr[d - 1] == b.basePtr[3 * d - 1]
  doAssert p.qw.basePtr[0] == w.basePtr[0]
  doAssert p.kw.basePtr[0] == w.basePtr[d]

block safetensors_index_shards:
  let dir = getTempDir() / "nimml_gpt2_shards"
  createDir(dir)
  defer: removeDir(dir)
  var a = initTable[string, Tensor]()
  var b = initTable[string, Tensor]()
  a["alpha"] = ones([2, 2])
  b["beta"] = zeros([3])
  fillPattern(b["beta"], 0.5)
  let shardA = dir / "a.safetensors"
  let shardB = dir / "b.safetensors"
  saveF32(shardA, a)
  saveF32(shardB, b)
  let indexPath = dir / "model.safetensors.index.json"
  writeFile(indexPath, $ %*{
    "metadata": {"total_size": "1"},
    "weight_map": {
      "alpha": "a.safetensors",
      "beta": "b.safetensors"
    }
  })
  let loaded = loadF32Index(indexPath)
  doAssert loaded.len == 2
  doAssert maxAbsDiff(loaded["alpha"], a["alpha"]) < 1e-7
  doAssert maxAbsDiff(loaded["beta"], b["beta"]) < 1e-7
  let viaPath = loadF32Path(dir)
  doAssert viaPath.len == 2
  let viaIndex = loadF32Path(indexPath)
  doAssert viaIndex.hasKey("alpha")

block gpt2_fused_import_logits_stable:
  ## Mini GPT-2-layout (vocab 32, d=8, 2 heads, 2 layers), tied, pre-norm.
  let c = gpt2Config(32, 16, 8, 2, 2, tieWordEmbeddings = true)
  doAssert gpt2TransformerConfig(c).preNorm
  let src = buildGpt2LanguageModel(c)
  src.training = false
  ## Remplir des poids déterministes via les vues nommées.
  var views = languageModelNamedWeightViews(src)
  doAssert views.hasKey("model.lm_head.bias")
  doAssert not views.hasKey("model.lm_head.weight")
  for _, t in views: fillPattern(t, 0.03)
  ## Biais head tied = 0 (souvent absent du state dict HF).
  views["model.lm_head.bias"].fill(0)
  src.weightsChanged()

  ## Exporter sous noms HF avec c_attn fusionné.
  var hf = initTable[string, Tensor]()
  hf["transformer.wte.weight"] = trCopy(views["model.embed.weight"])
  hf["transformer.wpe.weight"] = trCopy(views["model.pos.weight"])
  hf["transformer.ln_f.weight"] = trCopy(views["model.norm.weight"])
  hf["transformer.ln_f.bias"] = trCopy(views["model.norm.bias"])
  for i in 0..<2:
    let b = "model.blocks." & $i
    let h = "transformer.h." & $i
    hf[h & ".ln_1.weight"] = trCopy(views[b & ".norm1.weight"])
    hf[h & ".ln_1.bias"] = trCopy(views[b & ".norm1.bias"])
    hf[h & ".ln_2.weight"] = trCopy(views[b & ".norm2.weight"])
    hf[h & ".ln_2.bias"] = trCopy(views[b & ".norm2.bias"])
    let qw = views[b & ".attn.q.weight"]
    let kw = views[b & ".attn.k.weight"]
    let vw = views[b & ".attn.v.weight"]
    let d = 8
    var cattnw = empty([d, 3 * d])
    var cattnb = empty([3 * d])
    for r in 0..<d:
      for col in 0..<d:
        cattnw.basePtr[r * 3 * d + col] = qw.basePtr[r * d + col]
        cattnw.basePtr[r * 3 * d + d + col] = kw.basePtr[r * d + col]
        cattnw.basePtr[r * 3 * d + 2 * d + col] = vw.basePtr[r * d + col]
    for j in 0..<d:
      cattnb.basePtr[j] = views[b & ".attn.q.bias"].basePtr[j]
      cattnb.basePtr[d + j] = views[b & ".attn.k.bias"].basePtr[j]
      cattnb.basePtr[2 * d + j] = views[b & ".attn.v.bias"].basePtr[j]
    hf[h & ".attn.c_attn.weight"] = cattnw
    hf[h & ".attn.c_attn.bias"] = cattnb
    hf[h & ".attn.c_proj.weight"] = trCopy(views[b & ".attn.o.weight"])
    hf[h & ".attn.c_proj.bias"] = trCopy(views[b & ".attn.o.bias"])
    hf[h & ".mlp.c_fc.weight"] = trCopy(views[b & ".ff.up.weight"])
    hf[h & ".mlp.c_fc.bias"] = trCopy(views[b & ".ff.up.bias"])
    hf[h & ".mlp.c_proj.weight"] = trCopy(views[b & ".ff.down.weight"])
    hf[h & ".mlp.c_proj.bias"] = trCopy(views[b & ".ff.down.bias"])
  ## Pas de lm_head.weight (tie).

  let dir = getTempDir() / "nimml_gpt2_import"
  createDir(dir)
  defer: removeDir(dir)
  let weightPath = dir / "model.safetensors"
  saveF32(weightPath, hf)
  let cfgPath = dir / "config.json"
  writeFile(cfgPath, $ %*{
    "model_type": "gpt2",
    "architectures": ["GPT2LMHeadModel"],
    "vocab_size": 32,
    "n_positions": 16,
    "n_embd": 8,
    "n_layer": 2,
    "n_head": 2,
    "activation_function": "gelu_new",
    "layer_norm_epsilon": 1e-5,
    "tie_word_embeddings": true
  })

  let x = idsTensor(5, 32)
  let y0 = forward(src, x)

  let dst = loadGpt2LanguageModel(cfgPath, weightPath)
  dst.training = false
  let y1 = forward(dst, x)
  doAssert maxAbsDiff(y0, y1) < 1e-6

  ## loadF32Path sur le répertoire.
  let dst2 = buildGpt2LanguageModel(c)
  for p in dst2.params: p.fill(0)
  loadGpt2FromPath(dst2, dir)
  dst2.training = false
  doAssert maxAbsDiff(y0, forward(dst2, x)) < 1e-6

block gpt2_rejects_gelu_erf:
  let bad = gpt2Config(8, 8, 4, 1, 2, activation = "gelu")
  var rejected = false
  try: validateGpt2Config(bad)
  except ValueError: rejected = true
  doAssert rejected

block tied_named_views:
  var cfg = transformerConfig(4, 2, 8, true)
  cfg.preNorm = false
  let m = languageModel(10, 8, 1, cfg, tieEmbeddings = true)
  let v = languageModelNamedWeightViews(m)
  doAssert v.hasKey("model.lm_head.bias")
  doAssert not v.hasKey("model.lm_head.weight")
  doAssert v.hasKey("model.embed.weight")

block gpt2ConfigStrict:
  let dir = getTempDir() / "nimml_gpt2_config_strict"
  createDir(dir)
  defer: removeDir(dir)
  let path = dir / "config.json"
  let baseline = %*{
    "model_type":"gpt2", "vocab_size":23, "n_positions":16,
    "n_embd":8, "n_head":2, "n_layer":1, "n_inner":32,
    "scale_attn_weights":true, "scale_attn_by_inverse_layer_idx":false,
    "reorder_and_upcast_attn":false, "add_cross_attention":false
  }
  writeFile(path,$baseline)
  doAssert gpt2TransformerConfig(loadGpt2ConfigJson(path)).preNorm
  for key in ["scale_attn_weights","scale_attn_by_inverse_layer_idx",
              "reorder_and_upcast_attn","add_cross_attention","n_inner"]:
    let changed = parseJson($baseline)
    if key == "n_inner": changed[key] = %17
    else: changed[key] = %(not baseline[key].getBool())
    writeFile(path,$changed)
    var rejected = false
    try: discard loadGpt2ConfigJson(path)
    except ValueError: rejected = true
    doAssert rejected, key

echo "test_gpt2_import: ok"
