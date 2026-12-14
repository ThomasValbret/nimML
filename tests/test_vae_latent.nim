## Lot A VAE : reparam (grad-check), KL analytique, déterminisme RNG.
import std/math
import nimml
import nimml/nn/architectures/vae
import nimml/runtime/execution_context

proc close(a, b: Scalar, tol = 1e-4'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)),
    $a & " != " & $b & " (tol=" & $tol & ")"

proc closeT(a, b: Tensor, tol = 1e-4'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    close(ac.basePtr[i], bc.basePtr[i], tol)

block reparamForward:
  let mu = zeros([2, 3])
  let logvar = zeros([2, 3])  # std = 1
  let eps = ones([2, 3])
  let z = reparameterize(mu, logvar, eps = eps)
  # z = 0 + 1 * 1 = 1
  for i in 0..<z.numel:
    close(z.basePtr[i], 1.0'f32)
  echo "✔ reparameterize forward (std=1)"

block reparamGradCheck:
  ## Différences finies vs backward Autograd (ε fixé).
  let eps = empty([1, 2])
  eps.basePtr[0] = 0.5'f32
  eps.basePtr[1] = -1.0'f32
  var mu = empty([1, 2])
  mu.basePtr[0] = 0.3'f32
  mu.basePtr[1] = -0.7'f32
  var logvar = empty([1, 2])
  logvar.basePtr[0] = -0.4'f32
  logvar.basePtr[1] = 0.2'f32

  mu.requiresGrad = true
  logvar.requiresGrad = true
  let z = reparameterize(mu, logvar, eps = eps)
  let seed = ones([1, 2])  # ∂L/∂z = 1
  backward(z, seed)

  let h = 1e-3'f32
  # ∂z/∂μ ≈ 1
  close(mu.grad.basePtr[0], 1.0'f32, 1e-5)
  close(mu.grad.basePtr[1], 1.0'f32, 1e-5)
  # ∂z/∂logvar = 0.5 * std * eps
  for i in 0..1:
    let std = Scalar(exp(0.5 * float64(logvar.basePtr[i])))
    let analytic = 0.5'f32 * std * eps.basePtr[i]
    close(logvar.grad.basePtr[i], analytic, 1e-5)
    # numérique sur z[i] w.r.t logvar[i]
    var lp = empty(logvar.shape)
    lp.copyInto(logvar)
    lp.basePtr[i] = logvar.basePtr[i] + h
    var lm = empty(logvar.shape)
    lm.copyInto(logvar)
    lm.basePtr[i] = logvar.basePtr[i] - h
    noGrad:
      let zp = reparameterize(mu, lp, eps = eps)
      let zm = reparameterize(mu, lm, eps = eps)
      let num = (zp.basePtr[i] - zm.basePtr[i]) / (2.0'f32 * h)
      close(num, analytic, 5e-3)
  echo "✔ reparameterize gradient-check"

block klAnalytic:
  ## μ=0, logvar=0 → KL = 0
  let mu0 = zeros([4, 8])
  let lv0 = zeros([4, 8])
  noGrad:
    close(klDiagNormal(mu0, lv0).basePtr[0], 0.0'f32, 1e-6)

  ## Formule fermée manuelle vs klDiagNormal
  var mu = empty([2, 3])
  var lv = empty([2, 3])
  for i in 0..<6:
    mu.basePtr[i] = Scalar(0.1 * float32(i + 1))
    lv.basePtr[i] = Scalar(-0.05 * float32(i + 1))
  var expected: float64 = 0
  for i in 0..<6:
    let m = float64(mu.basePtr[i])
    let l = float64(lv.basePtr[i])
    expected += 0.5 * (exp(l) + m * m - 1.0 - l)
  expected /= 2.0  # mean over batch N=2
  noGrad:
    close(klDiagNormal(mu, lv).basePtr[0], Scalar(expected), 1e-5)

  ## Gradients KL (freeBits=0)
  mu.requiresGrad = true
  lv.requiresGrad = true
  let k = klDiagNormal(mu, lv)
  backward(k)
  let invN = 1.0'f32 / 2.0'f32
  for i in 0..<6:
    close(mu.grad.basePtr[i], invN * mu.basePtr[i], 1e-5)
    let l = float64(lv.basePtr[i])
    close(lv.grad.basePtr[i], invN * Scalar(0.5 * (exp(l) - 1.0)), 1e-5)
  echo "✔ klDiagNormal analytic + grads"

block freeBitsFloor:
  ## Dims sous le plancher ne contribuent pas au grad.
  let mu = zeros([2, 2])
  let lv = zeros([2, 2])  # KL per dim = 0 < freeBits
  mu.requiresGrad = true
  lv.requiresGrad = true
  let k = klDiagNormal(mu, lv, freeBits = 0.1'f32)
  # value = 0.1 + 0.1 = 0.2
  close(k.basePtr[0], 0.2'f32, 1e-5)
  backward(k)
  for i in 0..<4:
    close(mu.grad.basePtr[i], 0.0'f32)
    close(lv.grad.basePtr[i], 0.0'f32)
  echo "✔ KL free-bits floor"

block elboSmoke:
  let recon = zeros([2, 4])
  let target = zeros([2, 4])
  let mu = zeros([2, 3])
  let lv = zeros([2, 3])
  noGrad:
    let L = elboLoss(recon, target, mu, lv, reconKind = rkMSE, beta = 1.0)
    close(L.basePtr[0], 0.0'f32)
    let L0 = elboLoss(recon, target, mu, lv, beta = 0.0)
    close(L0.basePtr[0], 0.0'f32)
  echo "✔ elboLoss smoke"

block interpolateSmoke:
  let a = zeros([1, 2])
  let b = ones([1, 2])
  noGrad:
    let m = interpolate(a, b, 0.25'f32)
    close(m.basePtr[0], 0.25'f32)
    close(m.basePtr[1], 0.25'f32)
  echo "✔ interpolate"

block determinismSeed:
  let ctx = newExecutionContext(threads = 1, deterministic = true, seed = 42)
  var z1, z2: Tensor
  withContext(ctx):
    let mu = zeros([3, 4])
    let lv = zeros([3, 4])
    z1 = reparameterize(mu, lv)
    let snap = saveRngState(ctx)
    let zMid = reparameterize(mu, lv)
    loadRngState(ctx, snap)
    z2 = reparameterize(mu, lv)
    closeT(zMid, z2)
  # Nouveau contexte même seed → même premier tirage
  let ctxB = newExecutionContext(threads = 1, deterministic = true, seed = 42)
  withContext(ctxB):
    let mu = zeros([3, 4])
    let lv = zeros([3, 4])
    let zB = reparameterize(mu, lv)
    closeT(z1, zB)
  shutdown(ctx)
  shutdown(ctxB)
  echo "✔ déterminisme seed + saveRngState/loadRngState"

echo "OK test_vae_latent"
