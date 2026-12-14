## Qualification scan SSM séquentiel : discrétisation, formes, step≡scan, grad-check.
import std/math
import nimml/core/tensor
import nimml/nn/architectures/ssm

proc close(a, b: float32, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)),
           $a & " != " & $b & " (tol=" & $tol & ")"

proc maxAbsDiff(a, b: Tensor): float32 =
  doAssert a.shape == b.shape
  result = 0
  let pa = a.contiguous.basePtr
  let pb = b.contiguous.basePtr
  for i in 0..<a.numel:
    result = max(result, abs(pa[i] - pb[i]))

proc fillUniform(t: Tensor; lo, hi: float32; seed: var uint64) =
  ## LCG portable (pas de dépendance RNG globale pour ce test unitaire).
  let p = t.basePtr
  for i in 0..<t.numel:
    seed = seed * 6364136223846793005'u64 + 1'u64
    let u = float32((seed shr 33) and 0xffffffff'u64) / float32(0xffffffff'u64)
    p[i] = lo + (hi - lo) * u

block softplus_and_a_from_log:
  close(softplusScalar(0'f32), ln(2'f32), 1e-6)
  doAssert softplusScalar(30'f32) >= 29'f32
  doAssert aFromLog(0'f32) < 0
  close(aFromLog(0'f32), -1'f32, 1e-6)
  echo "OK softplus / A_log"

block discretize_mamba_shapes:
  let B = 2
  let T = 3
  let D = 4
  let N = 5
  var seed = 7'u64
  let aLog = zeros([D, N])
  let delta = zeros([B, T, D])
  let b = zeros([B, T, N])
  fillUniform(aLog, -1.0, 1.0, seed)
  fillUniform(delta, 0.01, 0.2, seed)
  fillUniform(b, -0.5, 0.5, seed)
  let aBar = zeros([B, T, D, N])
  let bBar = zeros([B, T, D, N])
  discretizeZohDiag(aLog, delta, b, aBar, bBar, zohMamba)
  # Vérifie ABar = exp(Δ * A) sur un point
  let d0 = 1
  let n0 = 2
  let bi = 0
  let t = 1
  let a = aFromLog(aLog.basePtr[d0 * N + n0])
  let dt = delta.basePtr[(bi * T + t) * D + d0]
  let expect = exp(dt * a)
  let got = aBar.basePtr[((bi * T + t) * D + d0) * N + n0]
  close(got, expect, 1e-6)
  let bv = b.basePtr[(bi * T + t) * N + n0]
  close(bBar.basePtr[((bi * T + t) * D + d0) * N + n0], dt * bv, 1e-6)
  echo "OK discretize Mamba"

block discretize_exact_zoh:
  let D = 2
  let N = 3
  let aLog = zeros([D, N])
  aLog.basePtr[0] = 0.5'f32
  let delta = ones([1, 1, D])
  delta.basePtr[0] = 0.1'f32
  delta.basePtr[1] = 0.1'f32
  let b = ones([1, 1, N])
  let aBar = zeros([1, 1, D, N])
  let bBar = zeros([1, 1, D, N])
  discretizeZohDiag(aLog, delta, b, aBar, bBar, zohExact)
  let a = aFromLog(0.5'f32)
  let ab = exp(0.1'f32 * a)
  close(aBar.basePtr[0], ab, 1e-6)
  close(bBar.basePtr[0], ((ab - 1'f32) / a) * 1'f32, 1e-5)
  echo "OK discretize exact ZOH"

block pack_bux:
  let B = 1
  let T = 2
  let D = 3
  let N = 4
  let bBar = ones([B, T, D, N])
  let x = zeros([B, T, D])
  for i in 0..<x.numel: x.basePtr[i] = float32(i + 1)
  let buX = zeros([B, T, D, N])
  packBuX(bBar, x, buX)
  for bi in 0..<B:
    for t in 0..<T:
      for d in 0..<D:
        let xv = x.basePtr[(bi * T + t) * D + d]
        for n in 0..<N:
          close(buX.basePtr[((bi * T + t) * D + d) * N + n], xv, 1e-6)
  echo "OK packBuX"

block scan_forward_shapes:
  let B = 2
  let T = 5
  let D = 3
  let N = 4
  var seed = 11'u64
  let aBar = zeros([B, T, D, N])
  let buX = zeros([B, T, D, N])
  let c = zeros([B, T, N])
  let dSkip = zeros([D])
  let x = zeros([B, T, D])
  fillUniform(aBar, 0.1, 0.9, seed)
  fillUniform(buX, -0.2, 0.2, seed)
  fillUniform(c, -0.5, 0.5, seed)
  fillUniform(dSkip, -0.1, 0.1, seed)
  fillUniform(x, -1.0, 1.0, seed)
  let y = zeros([B, T, D])
  let hSeq = zeros([B, T, D, N])
  ssmScanSequential(y, aBar, buX, c, dSkip, x, nil, hSeq)
  doAssert y.shape == @[B, T, D]
  doAssert hSeq.shape == @[B, T, D, N]
  # |ABar|<1 et entrées bornées → pas de NaN
  for i in 0..<y.numel:
    doAssert y.basePtr[i] == y.basePtr[i]
  echo "OK scan forward shapes"

block step_matches_scan:
  ## Boucle ssmScanStep ≡ forward plein (h0=0).
  let B = 1
  let T = 6
  let D = 2
  let N = 3
  var seed = 42'u64
  let aBar = zeros([B, T, D, N])
  let buX = zeros([B, T, D, N])
  let c = zeros([B, T, N])
  let dSkip = ones([D])
  let x = zeros([B, T, D])
  fillUniform(aBar, 0.2, 0.8, seed)
  fillUniform(buX, -0.3, 0.3, seed)
  fillUniform(c, -0.4, 0.4, seed)
  fillUniform(x, -0.5, 0.5, seed)
  let yScan = zeros([B, T, D])
  let hSeq = zeros([B, T, D, N])
  ssmScanSequential(yScan, aBar, buX, c, dSkip, x, nil, hSeq)

  let h = zeros([B, D, N])
  let yStep = zeros([B, T, D])
  let aStep = zeros([B, D, N])
  let buStep = zeros([B, D, N])
  let cStep = zeros([B, N])
  let xStep = zeros([B, D])
  let yOne = zeros([B, D])
  for t in 0..<T:
    for d in 0..<D:
      for n in 0..<N:
        aStep.basePtr[(d) * N + n] = aBar.basePtr[((0 * T + t) * D + d) * N + n]
        buStep.basePtr[(d) * N + n] = buX.basePtr[((0 * T + t) * D + d) * N + n]
      xStep.basePtr[d] = x.basePtr[t * D + d]
    for n in 0..<N:
      cStep.basePtr[n] = c.basePtr[t * N + n]
    ssmScanStep(yOne, h, aStep, buStep, cStep, dSkip, xStep)
    for d in 0..<D:
      yStep.basePtr[t * D + d] = yOne.basePtr[d]

  doAssert maxAbsDiff(yScan, yStep) < 1e-5'f32
  let hFinal = zeros([B, D, N])
  ssmScanSequentialFinalState(hFinal, hSeq)
  doAssert maxAbsDiff(h, hFinal) < 1e-5'f32
  echo "OK step ≡ scan"

block grad_check_scan_input:
  ## Différences finies sur BuX (smoke).
  let B = 1
  let T = 3
  let D = 2
  let N = 2
  var seed = 99'u64
  let aBar = zeros([B, T, D, N])
  let buX = zeros([B, T, D, N])
  let c = zeros([B, T, N])
  fillUniform(aBar, 0.3, 0.7, seed)
  fillUniform(buX, -0.2, 0.2, seed)
  fillUniform(c, -0.3, 0.3, seed)
  let y = zeros([B, T, D])
  let hSeq = zeros([B, T, D, N])
  ssmScanSequential(y, aBar, buX, c, nil, nil, nil, hSeq)
  let gy = ones([B, T, D])
  let gaBar = zeros([B, T, D, N])
  let gBuX = zeros([B, T, D, N])
  let gC = zeros([B, T, N])
  ssmScanSequentialBwd(gy, aBar, buX, c, nil, nil, nil, hSeq,
                       gaBar, gBuX, gC, nil, nil, nil)

  let eps = 1e-3'f32
  var ok = true
  # Sonde quelques indices BuX
  for idx in [0, buX.numel div 2, buX.numel - 1]:
    let old = buX.basePtr[idx]
    buX.basePtr[idx] = old + eps
    let y1 = zeros([B, T, D])
    let h1 = zeros([B, T, D, N])
    ssmScanSequential(y1, aBar, buX, c, nil, nil, nil, h1)
    var s1 = 0'f32
    for i in 0..<y1.numel: s1 += y1.basePtr[i]
    buX.basePtr[idx] = old - eps
    let y0 = zeros([B, T, D])
    let h0 = zeros([B, T, D, N])
    ssmScanSequential(y0, aBar, buX, c, nil, nil, nil, h0)
    var s0 = 0'f32
    for i in 0..<y0.numel: s0 += y0.basePtr[i]
    buX.basePtr[idx] = old
    let num = (s1 - s0) / (2'f32 * eps)
    let ana = gBuX.basePtr[idx]
    let tol = 5e-2'f32 * max(1'f32, max(abs(ana), abs(num)))
    if abs(ana - num) > tol:
      echo "FAIL gBuX idx=", idx, " ana=", ana, " num=", num
      ok = false
      break
  doAssert ok
  echo "OK grad-check BuX"

block config_smoke:
  let cfg = ssmConfig(64, nState = 16, expand = 2, convKernel = 4)
  doAssert cfg.d == 64 and cfg.nState == 16
  doAssert cfg.scan == sskAuto
  echo "OK SsmConfig"

echo "ALL test_ssm_scan passed"
