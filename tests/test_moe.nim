## M2 — MoeFfnLayer: shapes, grad-check, top-k=1 parity vs dense FFN, Autograd bridge.
import std/math
import nimml
import nimml/nn/moe

setGlobalSeed(7)

proc close(a, b: float64; atol = 0.002; rtol = 0.02): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc same(a, b: Tensor; tol = 0.002) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert close(float64(ac.basePtr[i]), float64(bc.basePtr[i]), tol, tol),
      "mismatch @" & $i

proc values(shape: openArray[int]; scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.31))

proc objective(y, g: Tensor): float64 =
  doAssert y.shape == g.shape
  let yc = y.contiguous
  let gc = g.contiguous
  for i in 0..<y.numel:
    result += float64(yc.basePtr[i]) * float64(gc.basePtr[i])

proc checkGrad(l: Layer; x: Tensor; checkParams = true; tol = 0.05) =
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
      l.name & " input gradient " & $i
  if checkParams:
    for k, p in l.params:
      for i in 0..<p.numel:
        let v = p.basePtr[i]
        p.basePtr[i] = v + eps
        let a = objective(forward(l, x), g)
        p.basePtr[i] = v - eps
        let b = objective(forward(l, x), g)
        p.basePtr[i] = v
        doAssert close(float64(l.grads[k].basePtr[i]),
          (a - b) / (2.0 * float64(eps)), tol, tol),
          l.name & " parameter gradient " & $k & ":" & $i
  l.training = true

proc copyParams(dst, src: Layer) =
  doAssert dst.params.len == src.params.len
  for i in 0..<src.params.len:
    dst.params[i].copyInto(src.params[i])

block smoke_shapes:
  var cfg = moeConfig(8, 16, 4, topK = 2)
  let moe = moeFfn(cfg)
  let x = values([2, 3, 8])
  let y = forward(moe, x)
  doAssert y.shape == @[2, 3, 8]
  discard backward(moe, ones(y.shape))
  let x2 = values([5, 8])
  let y2 = forward(moe, x2)
  doAssert y2.shape == @[5, 8]
  discard backward(moe, ones(y2.shape))
  echo "✔ smoke shapes [B,T,D] and [N,D]"

block grad_topk1:
  var cfg = moeConfig(4, 6, 3, topK = 1)
  cfg.normalizeTopK = true
  let moe = moeFfn(cfg)
  checkGrad(moe, values([1, 2, 4]))
  echo "✔ grad-check top-k=1"

block grad_topk2:
  var cfg = moeConfig(4, 5, 4, topK = 2)
  let moe = moeFfn(cfg)
  checkGrad(moe, values([1, 2, 4]), tol = 0.08)
  echo "✔ grad-check top-k=2"

block parity_dense_ffn:
  ## nExperts=1, topK=1 ≡ dense FFN with identical expert weights.
  let ff = feedForward(4, 7, ffGelu)
  var cfg = moeConfig(4, 7, 1, topK = 1, ffn = ffGelu)
  let moe = moeFfn(cfg)
  copyParams(moe.experts[0], ff)
  let x = values([2, 3, 4])
  moe.training = false
  ff.training = false
  same(forward(moe, x), forward(ff, x), 1e-5)
  echo "✔ top-k=1 / E=1 parity vs dense FFN"

block parity_biased_router:
  ## Force expert 0 via large bias; copy dense weights into expert 0.
  let ff = feedForward(4, 6, ffGelu)
  var cfg = moeConfig(4, 6, 4, topK = 1, ffn = ffGelu)
  let moe = moeFfn(cfg)
  copyParams(moe.experts[0], ff)
  moe.router.params[0].fill(0.0)  # W
  moe.router.params[1].fill(-20.0)
  moe.router.params[1].basePtr[0] = 20.0'f32
  let x = values([1, 4, 4])
  moe.training = false
  ff.training = false
  same(forward(moe, x), forward(ff, x), 1e-4)
  echo "✔ biased router top-k=1 parity"

block shared_expert_smoke:
  var cfg = moeConfig(4, 5, 2, topK = 1)
  cfg.sharedExpert = true
  let moe = moeFfn(cfg)
  let x = values([1, 2, 4])
  let y = forward(moe, x)
  discard backward(moe, ones(y.shape))
  checkGrad(moe, values([1, 2, 4]), tol = 0.08)
  echo "✔ shared expert smoke + grad"

block aux_scalar_and_internal_grad:
  var cfg = moeConfig(4, 5, 3, topK = 1)
  cfg.auxCoef = 0.01
  cfg.zLossCoef = 0.001
  let moe = moeFfn(cfg)
  let x = values([2, 2, 4])
  let pair = forwardCtx(moe, x)
  let ctx = MoeCtx(pair.ctx)
  doAssert ctx.auxLoss > 0.0 or ctx.zLoss > 0.0
  doAssert lastAuxLoss(ctx) == ctx.auxLoss + ctx.zLoss
  zeroLayerGrads(moe)
  discard backwardCtx(moe, pair.ctx, ones(pair.y.shape))
  # Router grads must be non-zero (task + aux/z).
  var routerGradNorm = 0.0
  for i in 0..<moe.router.grads[0].numel:
    routerGradNorm += abs(float64(moe.router.grads[0].basePtr[i]))
  doAssert routerGradNorm > 0.0
  echo "✔ aux/z scalars + router grad accumulation"

block autograd_bridge:
  var cfg = moeConfig(4, 5, 2, topK = 1)
  let moe = moeFfn(cfg)
  bindAutograd(moe)
  let x = values([1, 2, 4])
  x.requiresGrad = true
  let y = applyLayer(moe, x)
  let loss = sumT(y)
  backward(loss)
  doAssert x.grad != nil and x.grad.numel == x.numel
  echo "✔ Autograd applyLayer bridge"

block layerctx_two_forwards:
  ## Two forwards before backward — independent ctx (shared-weight safe).
  var cfg = moeConfig(4, 5, 2, topK = 1)
  let moe = moeFfn(cfg)
  bindAutograd(moe)
  let x1 = values([1, 2, 4], 0.2)
  let x2 = values([1, 2, 4], 0.5)
  x1.requiresGrad = true
  x2.requiresGrad = true
  let y1 = applyLayer(moe, x1)
  let y2 = applyLayer(moe, x2)
  backward(sumT(y1))
  backward(sumT(y2))
  doAssert x1.grad != nil and x2.grad != nil
  echo "✔ two forwards / LayerCtx isolation"

echo "OK test_moe"
