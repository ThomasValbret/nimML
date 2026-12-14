## Démo VAE : blobs synthétiques 8×8 (MNIST-like jouet) — MLP et Conv.
import std/math
import nimml
import nimml/nn/architectures/vae
import nimml/nn/layers/dense_fused
import nimml/runtime/execution_context

proc mseOf(a, b: Tensor): float32 =
  var acc: float64 = 0
  for i in 0..<a.numel:
    let d = float64(a.basePtr[i] - b.basePtr[i])
    acc += d * d
  float32(acc / float64(a.numel))

proc flattenBatch(x: Tensor): Tensor =
  ## [N,1,H,W] → [N, H*W]
  reshape(x.contiguous, [x.shape[0], x.numel div x.shape[0]])

echo "=== demo_vae : blobs synthétiques 8×8 ==="
let ctx = newExecutionContext(threads = 1, seed = 7, deterministic = true)
withContext(ctx):
  let imgs = syntheticBlobs(32, 8, 8, seed = 7)
  let flat = flattenBatch(imgs)

  # --- AE MLP ---
  setGlobalSeed(7)
  let ae = mlpAutoencoder(64, latent = 8, hidden = [64], outAct = daNone)
  let opt = adam(2e-2)
  var mse0, mse1: float32
  noGrad: mse0 = mseOf(forward(ae, flat), flat)
  for i in 0..<25:
    train(ae)
    zeroModelGrads(ae)
    let pred = forward(ae, flat)
    discard backward(ae, mseGrad(pred, flat))
    step(opt, params(ae), grads(ae))
  noGrad: mse1 = mseOf(forward(ae, flat), flat)
  echo "MLP AE  MSE: ", mse0, " → ", mse1

  # --- VAE MLP ---
  setGlobalSeed(8)
  let vae = mlpVae(64, latent = 8, hidden = [64], beta = 1.0)
  let l0 = trainVaeStep(vae, flat, lr = 3e-2)
  var lN = l0
  for i in 0..<30:
    lN = trainVaeStep(vae, flat, lr = 3e-2)
  echo "MLP VAE ELBO: ", l0, " → ", lN
  let gen = sample(vae, 4)
  echo "MLP VAE sample shape: ", gen.shape

  # --- Conv VAE ---
  setGlobalSeed(9)
  let cvae = convVae(1, 8, 8, latent = 8, midC = 4, beta = 1.0)
  let c0 = trainVaeStep(cvae, imgs, lr = 1e-2)
  var cN = c0
  for i in 0..<15:
    cN = trainVaeStep(cvae, imgs, lr = 1e-2)
  echo "Conv VAE ELBO: ", c0, " → ", cN
  let cgen = sample(cvae, 2)
  echo "Conv VAE sample shape: ", cgen.shape

  # Débruiteur : corruption + AE
  let noisy = corruptGaussian(flat, 0.15)
  noGrad:
    let cleaned = forward(ae, noisy)
    echo "Denoise MSE (noisy→clean target): ", mseOf(cleaned, flat)

shutdown(ctx)
echo "OK demo_vae"
