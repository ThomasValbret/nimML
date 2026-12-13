## Qualification cartographie HF → état nommé LM + parité des logits.
import std/[math, tables, os]
import nimml

setGlobalSeed(5)

proc fillIds(n: int): Tensor =
  result = empty([1, n])
  for i in 0..<n: result.basePtr[i] = Scalar((i mod 17) + 1)

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    result = max(result, abs(float64(a.basePtr[i]) - float64(b.basePtr[i])))

block named_roundtrip_logits:
  var cfg = transformerConfig(8, 2, 16, true)
  let m = languageModel(20, 8, 2, cfg)
  m.training = false
  let x = fillIds(4)
  let before = forward(m, x)
  let named = languageModelNamedWeights(m)
  doAssert named.hasKey("model.embed.weight")
  doAssert named.hasKey("model.blocks.0.attn.q.weight")
  doAssert named.hasKey("model.lm_head.bias")
  ## Zéroiser puis recharger.
  for p in m.params: p.fill(0)
  loadLanguageModelNamed(m, named)
  let after = forward(m, x)
  doAssert maxAbsDiff(before, after) < 1e-6

block gpt2_like_remap_logits_parity:
  var cfg = transformerConfig(8, 2, 16, true)
  let src = languageModel(20, 8, 2, cfg)
  let dst = languageModel(20, 8, 2, cfg)
  src.training = false
  dst.training = false
  ## Exporter sous noms HF, recharger via remap dans un modèle neuf (poids différents).
  let map = gpt2LikeNameMap(depth = 2)
  let hf = exportLanguageModelHf(src, map)
  doAssert hf.hasKey("transformer.wte.weight")
  doAssert hf.hasKey("transformer.h.0.attn.q_proj.weight")
  doAssert hf.hasKey("lm_head.weight")
  loadLanguageModelMapped(dst, hf, map)
  let x = fillIds(5)
  let y0 = forward(src, x)
  let y1 = forward(dst, x)
  doAssert maxAbsDiff(y0, y1) < 1e-6

block apply_map_passthrough:
  var t = initTable[string, Tensor]()
  t["model.embed.weight"] = ones([4, 2])
  let map = hfNameMap()
  let remapped = applyHfNameMap(t, map)
  doAssert remapped.hasKey("model.embed.weight")

block safetensors_named_roundtrip:
  var cfg = transformerConfig(4, 2, 8, true)
  let m = languageModel(10, 4, 1, cfg)
  m.training = false
  let path = getTempDir() / "nimml_hf_map.safetensors"
  let map = gpt2LikeNameMap(1)
  saveF32(path, exportLanguageModelHf(m, map))
  let loaded = loadF32(path)
  let m2 = languageModel(10, 4, 1, cfg)
  m2.training = false
  for p in m2.params: p.fill(0)
  loadLanguageModelMapped(m2, loaded, map)
  let x = fillIds(3)
  ## Vocab 10 : ids 1..3 ok
  doAssert maxAbsDiff(forward(m, x), forward(m2, x)) < 1e-6
  removeFile(path)

echo "test_hf_map: ok"
