## Qualification QLoRA : déquant par blocs, adaptateurs F32, mémoire, grads.
import std/[math, times, os]
import nimml

setGlobalSeed(21)

proc close(a, b: float64; atol = 2e-3, rtol = 2e-3): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc fillSin(shape: openArray[int]; scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 3) * 0.91))

block wrap_and_storage:
  let base = seqLinear(16, 12)
  for i in 0..<base.params[0].numel:
    base.params[0].basePtr[i] = Scalar(0.05 * sin(float64(i + 1)))
  let q = wrapQLora(base, rank = 2, bits = 4, blockSize = 32, alpha = 4.0'f32)
  doAssert q.params.len == 2
  doAssert q.scale == 2.0'f32
  let qBytes = qloraStorageBytes(q)
  let fBytes = qloraFloatBaseBytes(16, 12) + 16 * 2 * sizeof(Scalar) +
               2 * 12 * sizeof(Scalar)  # adapters alone vs full float base+adapters
  ## Stockage QLoRA (codes+scales+bias+A/B) < base F32 + A/B.
  let floatAll = qloraFloatBaseBytes(16, 12) + q.params[0].numel * sizeof(Scalar) +
                 q.params[1].numel * sizeof(Scalar)
  doAssert qBytes < floatAll
  echo "qlora_storage_bytes=", qBytes, " float_ref_bytes=", floatAll

block forward_near_base_when_adapters_zero:
  let base = seqLinear(8, 6)
  for i in 0..<base.params[0].numel:
    base.params[0].basePtr[i] = Scalar(0.1 * cos(float64(i)))
  for i in 0..<base.params[1].numel:
    base.params[1].basePtr[i] = Scalar(0.01 * float64(i))
  let q = wrapQLora(base, rank = 2, bits = 8, blockSize = 16, alpha = 1.0'f32)
  q.training = false
  base.training = false
  let x = fillSin([2, 3, 8])
  let yBase = forward(base, x)
  let yQ = forward(q, x)
  var maxDiff = 0.0
  for i in 0..<yBase.numel:
    maxDiff = max(maxDiff, abs(float64(yBase.basePtr[i]) - float64(yQ.basePtr[i])))
  ## INT8 par blocs : erreur de quantification bornée.
  doAssert maxDiff < 0.15, $maxDiff

block adapters_change_output_and_save:
  let base = seqLinear(8, 5)
  let q = wrapQLora(base, rank = 2, bits = 4, blockSize = 8, alpha = 4.0'f32)
  q.training = false
  let x = fillSin([1, 2, 8])
  let y0 = forward(q, x)
  for i in 0..<q.params[1].numel:
    q.params[1].basePtr[i] = Scalar(0.05 * float64((i mod 3) + 1))
  let y1 = forward(q, x)
  var diff = 0.0
  for i in 0..<y0.numel: diff += abs(float64(y1.basePtr[i] - y0.basePtr[i]))
  doAssert diff > 1e-4
  let path = getTempDir() / "nimml_qlora_test.safetensors"
  saveQLora(q, path)
  let q2 = wrapQLora(seqLinear(8, 5), rank = 2, bits = 4, blockSize = 8, alpha = 4.0'f32)
  loadQLora(q2, path)
  for i in 0..<q.params[1].numel:
    doAssert q2.params[1].basePtr[i] == q.params[1].basePtr[i]

block backward_adapters_only_finite:
  let base = seqLinear(8, 4)
  let q = wrapQLora(base, rank = 2, bits = 4, blockSize = 16, alpha = 2.0'f32)
  q.training = true
  zeroLayerGrads(q)
  let x = fillSin([1, 3, 8], 0.3)
  let y = forward(q, x)
  let g = fillSin(y.shape, 0.4)
  let dx = backward(q, g)
  for i in 0..<dx.numel:
    doAssert float64(dx.basePtr[i]) > -Inf and float64(dx.basePtr[i]) < Inf
  var adapterGrad = 0.0
  for gA in q.grads:
    for i in 0..<gA.numel: adapterGrad += abs(float64(gA.basePtr[i]))
  doAssert adapterGrad > 0.0
  ## Pas de tenseur de gradient pour la base quantifiée (seulement params A/B).
  doAssert q.params.len == 2 and q.grads.len == 2

block attach_lm_head:
  var cfg = transformerConfig(8, 2, 16, true)
  let m = languageModel(20, 8, 1, cfg)
  let q = attachQLoraHead(m, rank = 2, bits = 4, blockSize = 32)
  doAssert m.loraHead == q
  m.training = true
  let ids = empty([1, 4])
  for i in 0..<4: ids.basePtr[i] = Scalar((i mod 19) + 1)
  let logits = m.forwardMasked(ids, @[4])
  doAssert logits.shape == @[1, 4, 20]

block micro_bench_memory_speed:
  let inF = 64
  let outF = 64
  let base = seqLinear(inF, outF)
  for i in 0..<base.params[0].numel:
    base.params[0].basePtr[i] = Scalar(0.02 * sin(float64(i)))
  let q = wrapQLora(base, rank = 4, bits = 4, blockSize = 64, alpha = 1.0'f32)
  q.training = false
  base.training = false
  let x = fillSin([8, 16, inF], 0.1)
  let t0 = cpuTime()
  for _ in 0..<20: discard forward(base, x)
  let tFloat = cpuTime() - t0
  let t1 = cpuTime()
  for _ in 0..<20: discard forward(q, x)
  let tQ = cpuTime() - t1
  echo "qlora_fwd_s=", tQ, " float_fwd_s=", tFloat,
       " storage_ratio=", float64(qloraStorageBytes(q)) /
         float64(qloraFloatBaseBytes(inF, outF) + q.params[0].numel * sizeof(Scalar) +
                 q.params[1].numel * sizeof(Scalar))

echo "test_qlora: ok"
