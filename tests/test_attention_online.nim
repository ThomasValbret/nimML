## Audit E4r — parité numérique attention online (tuiles) vs dense.
import std/math
import nimml
import nimml/nn/layers/attention/dense
import nimml/nn/layers/attention/online

proc close(a, b: float64, atol = 1e-5, rtol = 1e-5): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc same(a, b: Tensor, atol = 1e-5, rtol = 1e-5) =
  doAssert a.shape == b.shape
  let ac = a.contiguous; let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert close(float64(ac.basePtr[i]), float64(bc.basePtr[i]), atol, rtol),
      "mismatch at " & $i & ": " & $ac.basePtr[i] & " vs " & $bc.basePtr[i]

proc values(shape: openArray[int], scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.31))

proc copyWeights(dst, src: AttentionLayer) =
  for i in 0..<src.params.len:
    dst.params[i].copyInto(src.params[i])

block hook_registered:
  doAssert gOnlineCore != nil
  doAssert DefaultOnlineTile > 0

block forward_parity_tiles:
  for tile in [1, 2, 3, 7, 64]:
    for cfg in [
      (d: 4, heads: 2, kv: 2, causal: false, window: 0, rope: 0.0,
       slopes: newSeq[float64]()),
      (d: 4, heads: 2, kv: 1, causal: true, window: 0, rope: 10000.0,
       slopes: newSeq[float64]()),
      (d: 4, heads: 2, kv: 1, causal: true, window: 2, rope: 0.0,
       slopes: @[0.1, 0.2])
    ]:
      let denseL = attention(cfg.d, cfg.heads, cfg.kv, cfg.causal, cfg.window,
                             cfg.rope, cfg.slopes, kernel = akDense)
      let onlineL = attention(cfg.d, cfg.heads, cfg.kv, cfg.causal, cfg.window,
                              cfg.rope, cfg.slopes, kernel = akOnline,
                              tileSize = tile)
      copyWeights(onlineL, denseL)
      let x = values([2, 5, cfg.d], 0.25)
      denseL.training = true
      onlineL.training = true
      let yD = forward(denseL, x)
      let yO = forward(onlineL, x)
      same(yD, yO, 1e-5, 1e-5)

block backward_parity_recompute:
  let denseL = attention(4, 2, 1, true, ropeBase = 10000.0, kernel = akDense)
  let onlineL = attention(4, 2, 1, true, ropeBase = 10000.0, kernel = akOnline,
                          tileSize = 2)
  copyWeights(onlineL, denseL)
  let x = values([1, 6, 4], 0.3)
  let g = values([1, 6, 4], 0.55)
  denseL.training = true
  onlineL.training = true
  discard forward(denseL, x)
  discard forward(onlineL, x)
  zeroLayerGrads(denseL)
  zeroLayerGrads(onlineL)
  let gD = backward(denseL, g)
  let gO = backward(onlineL, g)
  # Même recompute dense des probs en backward → parité serrée.
  same(gD, gO, 1e-5, 1e-5)
  for i in 0..<denseL.params.len:
    same(denseL.grads[i], onlineL.grads[i], 1e-5, 1e-5)

block set_kernel_api:
  let a = attention(4, 2, 2, true)
  doAssert a.kernel == akDense
  setAttentionKernel(a, akOnline, tileSize = 4)
  doAssert a.kernel == akOnline and a.tileSize == 4
  let x = values([1, 4, 4], 0.2)
  a.training = false
  let yOnline = forward(a, x)
  setAttentionKernel(a, akDense)
  let yDense = forward(a, x)
  same(yOnline, yDense, 1e-5, 1e-5)

block cross_masked_parity:
  let denseL = attention(4, 2, 1, true, window = 2, slopes = @[0.15, 0.25])
  let onlineL = attention(4, 2, 1, true, window = 2, slopes = @[0.15, 0.25],
                          kernel = akOnline, tileSize = 1)
  copyWeights(onlineL, denseL)
  let q = values([1, 4, 4], 0.3)
  let mem = values([1, 4, 4], 0.2)
  same(denseL.forwardCross(q, mem, @[3], @[4]),
       onlineL.forwardCross(q, mem, @[3], @[4]), 1e-5, 1e-5)

block long_seq_smoke:
  ## Tuiles << T : vérifie stabilité (pas de NaN) et parité vs dense.
  let t = 48
  let denseL = attention(16, 4, 2, true, ropeBase = 10000.0)
  let onlineL = attention(16, 4, 2, true, ropeBase = 10000.0,
                          kernel = akOnline, tileSize = 5)
  copyWeights(onlineL, denseL)
  let x = values([1, t, 16], 0.08)
  denseL.training = false
  onlineL.training = false
  let yD = forward(denseL, x)
  let yO = forward(onlineL, x)
  same(yD, yO, 2e-5, 2e-5)

block tile_skip_causal:
  ## Tuiles entièrement futures (j0 > q) doivent être sautées.
  let a = attention(4, 2, 2, true)
  doAssert tileFullyMasked(a, i = 3, j0 = 4, j1 = 8, qo = 0, ko = 0, keyLimit = 8)
  doAssert not tileFullyMasked(a, i = 5, j0 = 0, j1 = 4, qo = 0, ko = 0, keyLimit = 8)
  # Fenêtre : tuile trop ancienne.
  let w = attention(4, 2, 2, true, window = 2)
  doAssert tileFullyMasked(w, i = 7, j0 = 0, j1 = 4, qo = 0, ko = 0, keyLimit = 8)
  doAssert not tileFullyMasked(w, i = 7, j0 = 6, j1 = 8, qo = 0, ko = 0, keyLimit = 8)

block fused_tile_parity_window:
  ## Tampon de scores + saut de tuiles : parité vs dense (fenêtre + RoPE).
  let denseL = attention(8, 2, 1, true, window = 3, ropeBase = 10000.0,
                         slopes = @[0.1, 0.2])
  let onlineL = attention(8, 2, 1, true, window = 3, ropeBase = 10000.0,
                          slopes = @[0.1, 0.2], kernel = akOnline, tileSize = 3)
  copyWeights(onlineL, denseL)
  let x = values([2, 12, 8], 0.15)
  denseL.training = false
  onlineL.training = false
  same(forward(denseL, x), forward(onlineL, x), 2e-5, 2e-5)

echo "attention online OK"
