## Qualification SsmBlock : formes, Sequential, step≡forward, grad-check smoke.
import std/math
import nimml

proc maxAbsDiff(a, b: Tensor): float32 =
  doAssert a.shape == b.shape
  result = 0
  let pa = a.contiguous.basePtr
  let pb = b.contiguous.basePtr
  for i in 0..<a.numel:
    result = max(result, abs(pa[i] - pb[i]))

proc fillUniform(t: Tensor; lo, hi: float32; seed: var uint64) =
  let p = t.basePtr
  for i in 0..<t.numel:
    seed = seed * 6364136223846793005'u64 + 1'u64
    let u = float32((seed shr 33) and 0xffffffff'u64) / float32(0xffffffff'u64)
    p[i] = lo + (hi - lo) * u

block causal_conv_shapes:
  let l = causalConv1d(4, 3)
  var seed = 1'u64
  var x = empty([2, 5, 4])
  fillUniform(x, -0.5, 0.5, seed)
  let y = forward(l, x)
  doAssert y.shape == @[2, 5, 4]
  zeroLayerGrads(l)
  let gx = backward(l, ones(y.shape))
  doAssert gx.shape == x.shape
  echo "OK causalConv shapes"

block ssm_block_shapes:
  let cfg = ssmConfig(8, nState = 4, expand = 2, convKernel = 3,
                      scan = sskSequential)
  let l = ssmBlock(cfg)
  var seed = 2'u64
  var x = empty([2, 6, 8])
  fillUniform(x, -0.3, 0.3, seed)
  let y = forward(l, x)
  doAssert y.shape == @[2, 6, 8]
  for i in 0..<y.numel:
    doAssert y.basePtr[i] == y.basePtr[i] # not NaN
  zeroLayerGrads(l)
  let gx = backward(l, ones(y.shape))
  doAssert gx.shape == x.shape
  echo "OK SsmBlock shapes F/B"

block sequential_smoke:
  let cfg = ssmConfig(4, nState = 2, expand = 2, convKernel = 2,
                      scan = sskSequential)
  let m = sequential(ssmBlock(cfg), dense(4, 3))
  var seed = 3'u64
  var x = empty([1, 5, 4])
  fillUniform(x, -0.2, 0.2, seed)
  # Flatten last step for dense? Dense wants [B,F] — use reshape via last token
  let ySeq = forward(m.layers[0], x)
  doAssert ySeq.shape == @[1, 5, 4]
  echo "OK Sequential hosts SsmBlock"

block graph_smoke:
  let cfg = ssmConfig(4, nState = 2, expand = 2, convKernel = 2,
                      scan = sskSequential)
  let blk = ssmBlock(cfg)
  let g = graph("ssm")
  let inp = g.input("x")
  let h = g.node(blk, inp, name = "ssm0")
  discard g.output(h)
  let m = build(g)
  var seed = 4'u64
  var x = empty([1, 3, 4])
  fillUniform(x, -0.2, 0.2, seed)
  let y = forward(m, x)
  doAssert y.shape == @[1, 3, 4]
  echo "OK graph.node(SsmBlock)"

block step_matches_forward:
  let cfg = ssmConfig(4, nState = 3, expand = 2, convKernel = 3,
                      scan = sskSequential)
  let l = ssmBlock(cfg)
  l.training = false
  var seed = 5'u64
  let B = 1
  let T = 5
  let D = 4
  var x = empty([B, T, D])
  fillUniform(x, -0.4, 0.4, seed)
  let yFull = forward(l, x)
  let st = newSsmRecurrentState(cfg, B)
  let yStep = zeros([B, T, D])
  for t in 0..<T:
    let xt = empty([B, D])
    for b in 0..<B:
      for d in 0..<D:
        xt.basePtr[b * D + d] = x.basePtr[(b * T + t) * D + d]
    let yt = ssmStep(l, xt, st)
    for b in 0..<B:
      for d in 0..<D:
        yStep.basePtr[(b * T + t) * D + d] = yt.basePtr[b * D + d]
  let diff = maxAbsDiff(yFull, yStep)
  doAssert diff < 2e-4'f32, "step≡fwd diff=" & $diff
  echo "OK ssmStep ≡ forward (diff=", diff, ")"

block parallel_block_path:
  let cfg = ssmConfig(4, nState = 2, expand = 2, convKernel = 2,
                      scan = sskParallel)
  let l = ssmBlock(cfg)
  var seed = 6'u64
  var x = empty([1, 8, 4])
  fillUniform(x, -0.2, 0.2, seed)
  let y = forward(l, x)
  doAssert y.shape == @[1, 8, 4]
  zeroLayerGrads(l)
  discard backward(l, ones(y.shape))
  echo "OK SsmBlock parallel scan path"

block grad_check_smoke:
  let cfg = ssmConfig(3, nState = 2, expand = 2, convKernel = 2,
                      scan = sskSequential)
  let l = ssmBlock(cfg)
  var seed = 7'u64
  var x = empty([1, 3, 3])
  fillUniform(x, -0.15, 0.15, seed)
  let y = forward(l, x)
  zeroLayerGrads(l)
  let gx = backward(l, ones(y.shape))
  let eps = 1e-3'f32
  var ok = true
  for idx in [0, x.numel div 2, x.numel - 1]:
    let old = x.basePtr[idx]
    x.basePtr[idx] = old + eps
    var s1 = 0'f32
    let y1 = forward(l, x)
    for i in 0..<y1.numel: s1 += y1.basePtr[i]
    x.basePtr[idx] = old - eps
    var s0 = 0'f32
    let y0 = forward(l, x)
    for i in 0..<y0.numel: s0 += y0.basePtr[i]
    x.basePtr[idx] = old
    let num = (s1 - s0) / (2'f32 * eps)
    let ana = gx.basePtr[idx]
    let tol = 8e-2'f32 * max(1'f32, max(abs(ana), abs(num)))
    if abs(ana - num) > tol:
      echo "FAIL grad i=", idx, " ana=", ana, " num=", num
      ok = false
      break
  doAssert ok
  echo "OK SsmBlock grad-check smoke"

echo "ALL test_ssm_block passed"
