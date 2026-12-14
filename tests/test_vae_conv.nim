## Lot C : ConvVae smoke + upsample + synthetic blobs.
import std/math
import nimml
import nimml/nn/architectures/vae
import nimml/runtime/execution_context

proc mseOf(a, b: Tensor): float32 =
  var acc: float64 = 0
  for i in 0..<a.numel:
    let d = float64(a.basePtr[i] - b.basePtr[i])
    acc += d * d
  float32(acc / float64(a.numel))

block upsampleNearest:
  let up = upsampleNearest2d(2, "up")
  var x = zeros([1, 1, 2, 2])
  x.basePtr[0] = 1
  x.basePtr[1] = 2
  x.basePtr[2] = 3
  x.basePtr[3] = 4
  let y = forward(up, x)
  doAssert y.shape == @[1, 1, 4, 4]
  doAssert y.basePtr[0] == 1 and y.basePtr[1] == 1
  doAssert y.basePtr[4] == 1 and y.basePtr[5] == 1
  let gx = backward(up, ones(y.shape))
  doAssert gx.shape == @[1, 1, 2, 2]
  # chaque pixel source reçoit 2×2 = 4
  for i in 0..<4:
    doAssert abs(gx.basePtr[i] - 4.0'f32) < 1e-5
  echo "✔ upsampleNearest2d"

block convVaeTrainSmoke:
  setGlobalSeed(21)
  let ctx = newExecutionContext(threads = 1, seed = 21, deterministic = true)
  withContext(ctx):
    let x = syntheticBlobs(8, 8, 8, seed = 3)
    doAssert x.shape == @[8, 1, 8, 8]
    let vae = convVae(1, 8, 8, latent = 4, midC = 4, beta = 1.0)
    let l0 = trainVaeStep(vae, x, lr = 1e-2)
    var lN = l0
    for i in 0..<12:
      lN = trainVaeStep(vae, x, lr = 1e-2)
    doAssert lN < l0 * 1.05, "loss should not explode: " & $lN & " vs " & $l0
    vae.training = false
    let (mu, lv) = encode(vae, x)
    doAssert mu.shape == @[8, 4]
    let gen = sample(vae, 2)
    doAssert gen.shape == @[2, 1, 8, 8]
    noGrad:
      let recon = forward(vae, x)
      doAssert recon.shape == x.shape
      discard mseOf(recon, x)
    discard asModel(vae)
  shutdown(ctx)
  echo "✔ ConvVae smoke train/encode/sample"

echo "OK test_vae_conv"
