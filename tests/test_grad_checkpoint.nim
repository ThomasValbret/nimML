## Gradient checkpointing sur TransformerBlock : parité grads + mémoire.
import std/[math, times]
import nimml

setGlobalSeed(9)

proc close(a, b: float64; atol = 2e-3, rtol = 2e-3): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc fillSin(shape: openArray[int]; scale = 0.25): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 2) * 1.07))

proc copyParams(dst, src: Layer) =
  doAssert dst.params.len == src.params.len
  for i in 0..<dst.params.len:
    dst.params[i].copyInto(src.params[i])

block parity_vs_full_cache:
  var cfg = transformerConfig(16, 4, 32, true)
  cfg.ropeBase = 10000.0
  var cfgCk = cfg
  cfgCk.gradientCheckpoint = true
  let full = transformerBlock(cfg)
  let ckpt = transformerBlock(cfgCk)
  copyParams(ckpt, full)
  let x = fillSin([2, 8, 16], 0.3)
  let g = fillSin([2, 8, 16], 0.4)
  full.training = true
  ckpt.training = true
  zeroLayerGrads(full)
  zeroLayerGrads(ckpt)
  let y0 = forward(full, x)
  let y1 = forward(ckpt, x)
  for i in 0..<y0.numel:
    doAssert close(float64(y0.basePtr[i]), float64(y1.basePtr[i]), 1e-5, 1e-5)
  ## Après forward checkpoint : pas de cache QKV attention.
  doAssert attentionQkvCacheNumel(full.attn) > 0
  doAssert attentionQkvCacheNumel(ckpt.attn) == 0
  let dx0 = backward(full, g)
  let dx1 = backward(ckpt, g)
  for i in 0..<dx0.numel:
    doAssert close(float64(dx0.basePtr[i]), float64(dx1.basePtr[i]), 2e-3, 2e-3)
  for i in 0..<full.params.len:
    for j in 0..<full.grads[i].numel:
      doAssert close(float64(full.grads[i].basePtr[j]),
                     float64(ckpt.grads[i].basePtr[j]), 2e-3, 2e-3)

block retained_bytes_helper:
  let b = transformerBlockRetainedBytes(2, 64, 32, 2, 8)
  doAssert b == attentionTrainingCacheBytes(2, 64, 64, 32, 2, 8)
  doAssert b > 0

block micro_bench_speed:
  var cfg = transformerConfig(32, 4, 64, true)
  cfg.ropeBase = 10000.0
  var cfgCk = cfg
  cfgCk.gradientCheckpoint = true
  let full = transformerBlock(cfg)
  let ckpt = transformerBlock(cfgCk)
  copyParams(ckpt, full)
  let x = fillSin([1, 32, 32], 0.2)
  let g = fillSin([1, 32, 32], 0.2)
  proc run(l: TransformerBlockLayer): float64 =
    let t = cpuTime()
    for _ in 0..<8:
      zeroLayerGrads(l)
      l.training = true
      discard forward(l, x)
      discard backward(l, g)
    cpuTime() - t
  let tFull = run(full)
  let tCk = run(ckpt)
  ckpt.training = true
  discard forward(ckpt, x)
  let qkvAfterCkptFwd = attentionQkvCacheNumel(ckpt.attn)
  echo "grad_ckpt_fwd_bwd_s=", tCk, " full_fwd_bwd_s=", tFull,
       " retained_qkv_after_ckpt_fwd=", qkvAfterCkptFwd
  doAssert qkvAfterCkptFwd == 0

echo "test_grad_checkpoint: ok"
