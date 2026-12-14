## Parité scan parallèle ↔ séquentiel + helpers sélectifs.
import std/math
import nimml/core/tensor
import nimml/nn/architectures/ssm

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

block parallel_matches_sequential_fwd:
  for (B, T, D, N) in [(1, 1, 2, 2), (2, 7, 3, 4), (1, 64, 2, 8)]:
    var seed = uint64(1000 + T * 17 + D)
    let aBar = zeros([B, T, D, N])
    let buX = zeros([B, T, D, N])
    let c = zeros([B, T, N])
    let dSkip = zeros([D])
    let x = zeros([B, T, D])
    fillUniform(aBar, 0.15, 0.85, seed)
    fillUniform(buX, -0.25, 0.25, seed)
    fillUniform(c, -0.4, 0.4, seed)
    fillUniform(dSkip, -0.2, 0.2, seed)
    fillUniform(x, -1.0, 1.0, seed)
    let ySeq = zeros([B, T, D])
    let yPar = zeros([B, T, D])
    let hSeq = zeros([B, T, D, N])
    let hPar = zeros([B, T, D, N])
    ssmScanSequential(ySeq, aBar, buX, c, dSkip, x, nil, hSeq)
    ssmScanParallel(yPar, aBar, buX, c, dSkip, x, nil, hPar)
    let dy = maxAbsDiff(ySeq, yPar)
    let dh = maxAbsDiff(hSeq, hPar)
    doAssert dy < 1e-5'f32, "y T=" & $T & " diff=" & $dy
    doAssert dh < 1e-5'f32, "h T=" & $T & " diff=" & $dh
  echo "OK parallel ≡ sequential forward"

block parallel_with_h0:
  let B = 1
  let T = 5
  let D = 2
  let N = 3
  var seed = 55'u64
  let aBar = zeros([B, T, D, N])
  let buX = zeros([B, T, D, N])
  let c = zeros([B, T, N])
  let h0 = zeros([B, D, N])
  fillUniform(aBar, 0.2, 0.7, seed)
  fillUniform(buX, -0.2, 0.2, seed)
  fillUniform(c, -0.3, 0.3, seed)
  fillUniform(h0, -0.5, 0.5, seed)
  let ySeq = zeros([B, T, D])
  let yPar = zeros([B, T, D])
  let hSeq = zeros([B, T, D, N])
  let hPar = zeros([B, T, D, N])
  ssmScanSequential(ySeq, aBar, buX, c, nil, nil, h0, hSeq)
  ssmScanParallel(yPar, aBar, buX, c, nil, nil, h0, hPar)
  doAssert maxAbsDiff(ySeq, yPar) < 1e-5'f32
  doAssert maxAbsDiff(hSeq, hPar) < 1e-5'f32
  echo "OK parallel ≡ sequential with h0"

block parallel_bwd_via_hseq:
  ## Backward séquentiel sur hSeq produit par le parallèle → mêmes grads.
  let B = 1
  let T = 4
  let D = 2
  let N = 2
  var seed = 77'u64
  let aBar = zeros([B, T, D, N])
  let buX = zeros([B, T, D, N])
  let c = zeros([B, T, N])
  fillUniform(aBar, 0.25, 0.75, seed)
  fillUniform(buX, -0.15, 0.15, seed)
  fillUniform(c, -0.25, 0.25, seed)
  let ySeq = zeros([B, T, D])
  let yPar = zeros([B, T, D])
  let hSeq = zeros([B, T, D, N])
  let hPar = zeros([B, T, D, N])
  ssmScanSequential(ySeq, aBar, buX, c, nil, nil, nil, hSeq)
  ssmScanParallel(yPar, aBar, buX, c, nil, nil, nil, hPar)
  let gy = ones([B, T, D])
  let ga1 = zeros([B, T, D, N])
  let gbu1 = zeros([B, T, D, N])
  let gc1 = zeros([B, T, N])
  let ga2 = zeros([B, T, D, N])
  let gbu2 = zeros([B, T, D, N])
  let gc2 = zeros([B, T, N])
  ssmScanSequentialBwd(gy, aBar, buX, c, nil, nil, nil, hSeq,
                       ga1, gbu1, gc1, nil, nil, nil)
  ssmScanSequentialBwd(gy, aBar, buX, c, nil, nil, nil, hPar,
                       ga2, gbu2, gc2, nil, nil, nil)
  doAssert maxAbsDiff(ga1, ga2) < 1e-5'f32
  doAssert maxAbsDiff(gbu1, gbu2) < 1e-5'f32
  doAssert maxAbsDiff(gc1, gc2) < 1e-5'f32
  echo "OK parallel hSeq → sequential bwd parity"

block softplus_delta_clamp:
  let raw = zeros([2, 3, 4])
  for i in 0..<raw.numel: raw.basePtr[i] = float32(i) - 5'f32
  let delta = zeros(raw.shape)
  softplusDelta(raw, delta, 1e-3'f32, 0.1'f32)
  for i in 0..<delta.numel:
    doAssert delta.basePtr[i] >= 1e-3'f32 - 1e-7'f32
    doAssert delta.basePtr[i] <= 0.1'f32 + 1e-7'f32
  echo "OK softplusDelta clamp"

block resolve_scan_kind:
  let cfg = ssmConfig(32, scan = sskAuto, parallelThresh = 64)
  doAssert resolveScanKind(cfg, 32, training = true) == sskSequential
  doAssert resolveScanKind(cfg, 64, training = true) == sskParallel
  doAssert resolveScanKind(cfg, 128, training = false) == sskSequential
  let cfgP = ssmConfig(32, scan = sskParallel)
  doAssert resolveScanKind(cfgP, 1, training = false) == sskParallel
  echo "OK resolveScanKind"

block init_alog:
  let aLog = zeros([4, 8])
  initALog(aLog, 1e-3'f32, 1e-1'f32)
  for i in 0..<aLog.numel:
    doAssert aFromLog(aLog.basePtr[i]) < 0
  echo "OK initALog"

echo "ALL test_ssm_parallel passed"
