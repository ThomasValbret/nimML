## Autoencodeur MLP + corruption gaussienne (débruiteur).
import ../../../core/tensor
import ../../../data/rng
import ../../model
import ../../layers/[dense_fused, linear]
import ./latent

proc mlpAutoencoder*(inF, latent: int;
                     hidden: openArray[int] = [128, 64];
                     hiddenAct = daRelu;
                     outAct = daNone;
                     name = "ae"): Model =
  ## Sequential encodeur → bottleneck `latent` → décodeur miroir → `inF`.
  doAssert inF > 0 and latent > 0
  result = sequential(name)
  var prev = inF
  for i, h in hidden:
    result.add(denseFused(prev, h, hiddenAct, name = name & "/enc" & $i))
    prev = h
  result.add(dense(prev, latent, name = name & "/z"))
  prev = latent
  for i in countdown(hidden.len - 1, 0):
    let h = hidden[i]
    let j = hidden.len - 1 - i
    result.add(denseFused(prev, h, hiddenAct, name = name & "/dec" & $j))
    prev = h
  if outAct == daNone:
    result.add(dense(prev, inF, name = name & "/out"))
  else:
    result.add(denseFused(prev, inF, outAct, name = name & "/out"))

proc corruptGaussian*(x: Tensor; sigma: float; rng: Rng = nil): Tensor =
  ## x_noisy = x + σ · ε, ε ~ N(0,I). RNG : argument ou flux VAE du ctx courant.
  doAssert sigma >= 0.0
  result = empty(x.shape)
  result.copyInto(x)
  if sigma == 0.0: return
  let r = if rng.isNil: defaultVaeRng() else: rng
  var noise = empty(x.shape)
  normalInto(r, noise, 0.0, sigma)
  let pn = noise.basePtr
  let pr = result.basePtr
  for i in 0..<result.numel:
    pr[i] = pr[i] + pn[i]
