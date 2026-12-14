## Lot B VAE : AE recon↓, débruiteur, VAE ELBO step, sample/interpolate.
import std/math
import nimml
import nimml/nn/architectures/vae
import nimml/nn/layers/dense_fused
import nimml/runtime/execution_context

proc close(a, b: Scalar, tol = 1e-4'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)),
    $a & " != " & $b

proc mseOf(a, b: Tensor): float32 =
  var acc: float64 = 0
  for i in 0..<a.numel:
    let d = float64(a.basePtr[i] - b.basePtr[i])
    acc += d * d
  float32(acc / float64(a.numel))

proc toyBatch(n, d: int): Tensor =
  result = empty([n, d])
  for i in 0..<n:
    for j in 0..<d:
      let t = float32(j) / float32(max(d, 1))
      result.basePtr[i * d + j] =
        Scalar(0.5 + 0.4 * sin(6.2831853'f32 * (t + 0.1 * float32(i))))

block aeReconstructionImproves:
  setGlobalSeed(11)
  let inF = 16
  let ae = mlpAutoencoder(inF, latent = 4, hidden = [32], hiddenAct = daRelu)
  let x = toyBatch(32, inF)
  var mse0: float32
  noGrad:
    mse0 = mseOf(forward(ae, x), x)
  let opt = adam(2e-2)
  var last: float32 = mse0
  for stepIdx in 0..<40:
    train(ae)
    zeroModelGrads(ae)
    let pred = forward(ae, x)
    let gy = mseGrad(pred, x)
    discard backward(ae, gy)
    step(opt, params(ae), grads(ae))
    noGrad:
      last = mseOf(forward(ae, x), x)
  doAssert last < mse0 * 0.85, "AE recon should improve: " & $last & " vs " & $mse0
  echo "✔ AE reconstruction improves (", mse0, " → ", last, ")"

block denoisingCorrupt:
  let ctx = newExecutionContext(threads = 1, seed = 7, deterministic = true)
  withContext(ctx):
    let x = ones([2, 4])
    let n1 = corruptGaussian(x, 0.5)
    let snap = saveRngState(ctx)
    let n2a = corruptGaussian(x, 0.5)
    loadRngState(ctx, snap)
    let n2b = corruptGaussian(x, 0.5)
    for i in 0..<n2a.numel:
      close(n2a.basePtr[i], n2b.basePtr[i])
    var diff = false
    for i in 0..<n1.numel:
      if abs(n1.basePtr[i] - x.basePtr[i]) > 1e-6: diff = true
    doAssert diff
  shutdown(ctx)
  echo "✔ corruptGaussian + RNG snapshot"

block vaeElboStepAndSample:
  setGlobalSeed(3)
  let ctx = newExecutionContext(threads = 1, seed = 123, deterministic = true)
  withContext(ctx):
    let inF = 12
    let vae = mlpVae(inF, latent = 3, hidden = [24], beta = 1.0'f32)
    let x = toyBatch(16, inF)
    let l0 = trainVaeStep(vae, x, lr = 5e-2)
    var lN = l0
    for i in 0..<35:
      lN = trainVaeStep(vae, x, lr = 5e-2)
    doAssert lN < l0, "ELBO loss should drop: " & $lN & " vs " & $l0
    vae.training = false
    let (mu, logvar) = encode(vae, x)
    doAssert mu.shape == @[16, 3] and logvar.shape == @[16, 3]
    let gen = sample(vae, 4)
    doAssert gen.shape == @[4, inF]
    let x0 = slice(x, 0, 0, 1).contiguous
    let x1 = slice(x, 0, 1, 2).contiguous
    let mid = interpolateEncode(vae, x0, x1, 0.5'f32)
    doAssert mid.shape == @[1, inF]
    let bvae = betaVae(inF, 3, hidden = [16], beta = 4.0)
    doAssert bvae.beta == 4.0'f32
    let m = asModel(bvae)
    discard forward(m, x)
  shutdown(ctx)
  echo "✔ VAE ELBO steps + encode/sample/interpolate"

echo "OK test_vae_train"
