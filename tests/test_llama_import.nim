## PR1 — RoPE NeoX + import Llama (transpose, GQA, SwiGLU) → LanguageModel.
import std/[math, os, strutils, tables, json]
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

block rope_rotate_half_formula:
  ## q' = q*cos + rotate_half(q)*sin  (HF Llama / NeoX).
  let dh = 4
  let half = dh div 2
  let x = empty([1, 2, dh])
  fillPattern(x, 0.5)
  let y = trCopy(x)
  let cfg = ropeConfig(10000.0, layout = rlRotateHalf)
  applyRotary(x, 1, dh, 0, cfg)
  for i in 0..<2:
    for j in 0..<half:
      let angle = float64(i) / pow(10000.0, float64(2 * j) / float64(dh))
      let c = cos(angle)
      let s = sin(angle)
      let u = float64(y.basePtr[i * dh + j])
      let v = float64(y.basePtr[i * dh + half + j])
      doAssert abs(float64(x.basePtr[i * dh + j]) - (u * c - v * s)) < 1e-5
      doAssert abs(float64(x.basePtr[i * dh + half + j]) - (v * c + u * s)) < 1e-5

block rope_rotate_half_inverse:
  let x = empty([2, 3, 8])
  fillPattern(x, 0.3)
  let orig = trCopy(x)
  let cfg = ropeConfig(10000.0, layout = rlRotateHalf)
  applyRotary(x, 2, 4, 1, cfg)
  applyRotary(x, 2, 4, 1, cfg, inverse = true)
  doAssert maxAbsDiff(x, orig) < 1e-5

block transpose_weight_layout:
  let w = empty([3, 5])
  fillPattern(w)
  let t = transposeWeight(w)
  doAssert t.shape == @[5, 3]
  doAssert t.basePtr[0] == w.basePtr[0]
  doAssert t.basePtr[1] == w.basePtr[5]

block llama_rejects_rope_scaling:
  let dir = getTempDir() / "nimml_llama_bad_cfg"
  createDir(dir)
  defer: removeDir(dir)
  let cfgPath = dir / "config.json"
  writeFile(cfgPath, $ %*{
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "rope_scaling": {"type": "linear", "factor": 2.0}
  })
  var rejected = false
  try: discard loadLlamaConfigJson(cfgPath)
  except ValueError: rejected = true
  doAssert rejected

block llama_rejects_non_silu:
  let bad = llamaConfig(32, 8, 16, 1, 4, hiddenAct = "gelu")
  var rejected = false
  try: validateLlamaConfig(bad)
  except ValueError: rejected = true
  doAssert rejected

block llama_fused_import_logits_stable:
  ## Mini Llama-layout: vocab 32, d=8, heads=4, kv=2 (GQA), SwiGLU, untied.
  let c = llamaConfig(32, 8, 16, 2, 4, numKeyValueHeads = 2,
                      maxPositionEmbeddings = 16, tieWordEmbeddings = false)
  let src = buildLlamaLanguageModel(c)
  src.training = false
  doAssert src.backbone.cfg.norm == snRms
  doAssert src.backbone.cfg.ffn == ffSwiGlu
  doAssert src.backbone.cfg.kvHeads == 2
  doAssert src.backbone.cfg.rope.layout == rlRotateHalf
  doAssert src.backbone.position.kind == pkNone

  var views = languageModelNamedWeightViews(src)
  doAssert views.hasKey("model.lm_head.weight")
  doAssert views.hasKey("model.blocks.0.ff.gate.weight")
  doAssert not views.hasKey("model.pos.weight")
  doAssert not views.hasKey("model.norm.bias")
  for _, t in views: fillPattern(t, 0.03)
  ## Biais Linear = 0 (absents HF).
  for k, t in views:
    if k.endsWith(".bias"): t.fill(0)
  src.weightsChanged()

  ## Exporter sous noms HF (Linear = transpose de SeqLinear).
  var hf = initTable[string, Tensor]()
  hf["model.embed_tokens.weight"] = trCopy(views["model.embed.weight"])
  hf["model.norm.weight"] = trCopy(views["model.norm.weight"])
  hf["lm_head.weight"] = transposeWeight(views["model.lm_head.weight"])
  for i in 0..<2:
    let b = "model.blocks." & $i
    let h = "model.layers." & $i
    hf[h & ".input_layernorm.weight"] = trCopy(views[b & ".norm1.weight"])
    hf[h & ".post_attention_layernorm.weight"] = trCopy(views[b & ".norm2.weight"])
    hf[h & ".self_attn.q_proj.weight"] = transposeWeight(views[b & ".attn.q.weight"])
    hf[h & ".self_attn.k_proj.weight"] = transposeWeight(views[b & ".attn.k.weight"])
    hf[h & ".self_attn.v_proj.weight"] = transposeWeight(views[b & ".attn.v.weight"])
    hf[h & ".self_attn.o_proj.weight"] = transposeWeight(views[b & ".attn.o.weight"])
    hf[h & ".mlp.gate_proj.weight"] = transposeWeight(views[b & ".ff.gate.weight"])
    hf[h & ".mlp.up_proj.weight"] = transposeWeight(views[b & ".ff.up.weight"])
    hf[h & ".mlp.down_proj.weight"] = transposeWeight(views[b & ".ff.down.weight"])

  let dir = getTempDir() / "nimml_llama_import"
  createDir(dir)
  defer: removeDir(dir)
  let weightPath = dir / "model.safetensors"
  saveF32(weightPath, hf)
  let cfgPath = dir / "config.json"
  writeFile(cfgPath, $ %*{
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 16,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": false,
    "attention_bias": false,
    "rope_scaling": nil
  })

  let x = idsTensor(5, 32)
  let y0 = forward(src, x)

  let dst = loadLlamaLanguageModel(cfgPath, weightPath)
  dst.training = false
  doAssert maxAbsDiff(y0, forward(dst, x)) < 1e-6

  let dst2 = buildLlamaLanguageModel(c)
  for p in dst2.params: p.fill(0)
  loadLlamaFromPath(dst2, dir)
  dst2.training = false
  doAssert maxAbsDiff(y0, forward(dst2, x)) < 1e-6

block llama_tied_embeddings:
  let c = llamaConfig(16, 8, 16, 1, 4, numKeyValueHeads = 4,
                      maxPositionEmbeddings = 8, tieWordEmbeddings = true)
  let m = buildLlamaLanguageModel(c)
  m.training = false
  var views = languageModelNamedWeightViews(m)
  doAssert views.hasKey("model.lm_head.bias")
  doAssert not views.hasKey("model.lm_head.weight")
  for _, t in views: fillPattern(t, 0.02)
  for k, t in views:
    if k.endsWith(".bias"): t.fill(0)
  m.weightsChanged()
  var hf = initTable[string, Tensor]()
  hf["model.embed_tokens.weight"] = trCopy(views["model.embed.weight"])
  hf["model.norm.weight"] = trCopy(views["model.norm.weight"])
  let b = "model.blocks.0"
  let h = "model.layers.0"
  hf[h & ".input_layernorm.weight"] = trCopy(views[b & ".norm1.weight"])
  hf[h & ".post_attention_layernorm.weight"] = trCopy(views[b & ".norm2.weight"])
  hf[h & ".self_attn.q_proj.weight"] = transposeWeight(views[b & ".attn.q.weight"])
  hf[h & ".self_attn.k_proj.weight"] = transposeWeight(views[b & ".attn.k.weight"])
  hf[h & ".self_attn.v_proj.weight"] = transposeWeight(views[b & ".attn.v.weight"])
  hf[h & ".self_attn.o_proj.weight"] = transposeWeight(views[b & ".attn.o.weight"])
  hf[h & ".mlp.gate_proj.weight"] = transposeWeight(views[b & ".ff.gate.weight"])
  hf[h & ".mlp.up_proj.weight"] = transposeWeight(views[b & ".ff.up.weight"])
  hf[h & ".mlp.down_proj.weight"] = transposeWeight(views[b & ".ff.down.weight"])
  let dir = getTempDir() / "nimml_llama_tied"
  createDir(dir)
  defer: removeDir(dir)
  saveF32(dir / "model.safetensors", hf)
  writeFile(dir / "config.json", $ %*{
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "vocab_size": 16,
    "hidden_size": 8,
    "intermediate_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "max_position_embeddings": 8,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "hidden_act": "silu",
    "tie_word_embeddings": true
  })
  let y0 = forward(m, idsTensor(3, 16))
  let dst = loadLlamaLanguageModel(dir / "config.json", dir / "model.safetensors")
  dst.training = false
  doAssert maxAbsDiff(y0, forward(dst, idsTensor(3, 16))) < 1e-6

echo "test_llama_import: ok"
