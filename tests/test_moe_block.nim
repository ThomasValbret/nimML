## M4 — TransformerBlock with polymorphic ff (dense default / MoE opt-in).
import std/math
import nimml

setGlobalSeed(19)

proc close(a, b: float64; atol = 0.002; rtol = 0.02): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc values(shape: openArray[int]; scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.09))

proc objective(y, g: Tensor): float64 =
  let yc = y.contiguous
  let gc = g.contiguous
  for i in 0..<y.numel:
    result += float64(yc.basePtr[i]) * float64(gc.basePtr[i])

proc checkGrad(l: Layer; x: Tensor; tol = 0.08) =
  const eps = 0.001'f32
  l.training = true
  zeroLayerGrads(l)
  let g = values(forward(l, x).shape, 0.7)
  let dx = backward(l, g)
  l.training = false
  for i in 0..<x.numel:
    let v = x.basePtr[i]
    x.basePtr[i] = v + eps
    let a = objective(forward(l, x), g)
    x.basePtr[i] = v - eps
    let b = objective(forward(l, x), g)
    x.basePtr[i] = v
    doAssert close(float64(dx.basePtr[i]), (a - b) / (2.0 * float64(eps)), tol, tol),
      "input grad " & $i
  l.training = true

block dense_default_unchanged:
  var cfg = transformerConfig(4, 2, 6)
  doAssert cfg.ffnBackend == fbDense
  let b = transformerBlock(cfg)
  let oldApi: FeedForwardLayer = b.ff
  doAssert oldApi == denseFfn(b)
  doAssert denseFfn(b) != nil
  doAssert asMoeFfn(b) == nil
  doAssert requireDenseFfn(b) == denseFfn(b)
  checkGrad(b, values([1, 2, 4]))
  echo "✔ dense default TransformerBlock"

block enable_moe_block:
  var cfg = transformerConfig(4, 2, 6)
  enableMoe(cfg, nExperts = 3, topK = 1)
  doAssert cfg.ffnBackend == fbMoe
  doAssert cfg.moe.nExperts == 3 and cfg.moe.topK == 1
  doAssert cfg.moe.d == 4 and cfg.moe.hidden == 6
  let b = transformerBlock(cfg)
  doAssert denseFfn(b) == nil
  doAssert asMoeFfn(b) != nil
  let x = values([1, 3, 4])
  let y = forward(b, x)
  doAssert y.shape == @[1, 3, 4]
  discard backward(b, ones(y.shape))
  checkGrad(b, values([1, 2, 4]), tol = 0.1)
  echo "✔ MoE TransformerBlock forward/backward + grad"

block moe_topk2_smoke:
  var cfg = transformerConfig(4, 2, 5)
  enableMoe(cfg, nExperts = 4, topK = 2)
  cfg.moe.auxCoef = 0.01
  let b = transformerBlock(cfg)
  let x = values([2, 2, 4])
  let y = forward(b, x)
  discard backward(b, ones(y.shape))
  doAssert y.shape == x.shape
  echo "✔ MoE top-k=2 block smoke"

block require_dense_raises_on_moe:
  var cfg = transformerConfig(4, 2, 6)
  enableMoe(cfg, 2, 1)
  let b = transformerBlock(cfg)
  var raised = false
  try: discard requireDenseFfn(b)
  except ValueError: raised = true
  doAssert raised
  echo "✔ requireDenseFfn rejects MoE"

block lm_with_moe_block:
  var cfg = transformerConfig(4, 2, 6, true)
  enableMoe(cfg, nExperts = 2, topK = 1)
  let m = languageModel(8, 10, 2, cfg)
  m.training = true
  var rejected = false
  try: quantizeReversible(m)
  except ValueError: rejected = true
  doAssert rejected and m.training and not languageModelUsesQuant(m)
  let ids = empty([1, 3])
  for i, id in [1, 2, 4]: ids.basePtr[i] = Scalar(id)
  let logits = forward(m, ids)
  doAssert logits.shape[^1] == 8
  discard backward(m, ones(logits.shape))
  echo "✔ LanguageModel with MoE blocks"

echo "OK test_moe_block"
