## Espace latent : reparamétrisation, prior, interpolation.
## ε issu d'un flux RNG du ExecutionContext (sérialisable via saveRngState).
import std/math
import ../../../core/[alloc, tensor, autograd]
import ../../../data/rng
import ../../../runtime/execution_context
import ../../../ops/elementwise

const VaeReparamStreamId* = 0x0AEB_001'u64
  ## Flux RNG dédié à la reparamétrisation VAE (tag 0x0AEB001 ; snapshot via saveRngState).

proc defaultVaeRng*(): Rng =
  ## RNG du flux reparam sur le ExecutionContext courant.
  currentExecutionContext().rngStream(VaeReparamStreamId)

proc resolveRng(rng: Rng): Rng {.inline.} =
  if rng.isNil: defaultVaeRng() else: rng

proc samplePrior*(shape: openArray[int]; rng: Rng = nil): Tensor =
  ## ε ~ N(0, I) de forme `shape`.
  result = empty(@shape)
  normalInto(resolveRng(rng), result, 0.0, 1.0)

proc interpolate*(z0, z1: Tensor; t: Scalar): Tensor =
  ## Interpolation linéaire : (1−t)·z0 + t·z1.
  doAssert z0.shape == z1.shape, "interpolate: formes identiques requises"
  let omt = 1.0'f32 - t
  result = empty(z0.shape)
  let p0 = z0.basePtr
  let p1 = z1.basePtr
  let pr = result.basePtr
  let n = z0.numel
  for i in 0..<n:
    pr[i] = omt * p0[i] + t * p1[i]
  if isGradEnabled() and (z0.requiresGrad or z1.requiresGrad):
    let a = z0
    let b = z1
    let tt = t
    let o = omt
    makeParallelOp(result, @[z0, z1], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      if a.requiresGrad:
        var ga = empty(g.shape)
        ga.scaleInto(g, o)
        emit(a, ga)
      if b.requiresGrad:
        var gb = empty(g.shape)
        gb.scaleInto(g, tt)
        emit(b, gb))

proc reparameterize*(mu, logvar: Tensor; rng: Rng = nil;
                     eps: Tensor = nil): Tensor =
  ## z = μ + exp(0.5·logvar) · ε  avec ε ~ N(0,I) (détaché).
  ## Si `eps` est fourni, il est réutilisé (tests / reprise) ; sinon tiré via `rng`.
  doAssert mu.shape == logvar.shape, "reparameterize: mu/logvar formes identiques"
  let noise =
    if eps.isNil:
      samplePrior(mu.shape, rng)
    else:
      doAssert eps.shape == mu.shape, "reparameterize: eps forme = mu"
      eps
  result = empty(mu.shape)
  let pm = mu.basePtr
  let pl = logvar.basePtr
  let pe = noise.basePtr
  let pz = result.basePtr
  let n = mu.numel
  # std = exp(0.5 * logvar) ; z = mu + std * eps
  var stdBuf = newSeq[Scalar](n)
  for i in 0..<n:
    let std = Scalar(exp(0.5 * float64(pl[i])))
    stdBuf[i] = std
    pz[i] = pm[i] + std * pe[i]
  if isGradEnabled() and (mu.requiresGrad or logvar.requiresGrad):
    let pmu = mu
    let plv = logvar
    let stds = stdBuf
    let ep = noise
    makeParallelOp(result, @[mu, logvar], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      let pg = g.basePtr
      let nn = g.numel
      if pmu.requiresGrad:
        var gmu = empty(pmu.shape)
        let pgm = gmu.basePtr
        for i in 0..<nn: pgm[i] = pg[i]
        emit(pmu, gmu)
      if plv.requiresGrad:
        var glv = empty(plv.shape)
        let pgl = glv.basePtr
        let pe2 = ep.basePtr
        for i in 0..<nn:
          # ∂z/∂logvar = 0.5 * std * eps
          pgl[i] = pg[i] * 0.5'f32 * stds[i] * pe2[i]
        emit(plv, glv), extraReads = @[ep])
