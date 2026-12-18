## KL diagonale vs N(0,I) et perte ELBO (reconstruction + β·KL).
## Free bits : plancher par dimension latente (moyenne batch) avant somme.
import std/math
import ../../../core/[alloc, tensor, autograd]
import ../../../ops/[elementwise, losses]
import ./latent
export latent

type
  ReconKind* = enum
    rkMSE
    rkBCE
    rkBCElogits

proc klElementTerms(mu, logvar: Tensor): Tensor =
  ## Termes élément-wise : 0.5 · (exp(logvar) + μ² − 1 − logvar).
  doAssert mu.shape == logvar.shape
  result = empty(mu.shape)
  let pm = mu.basePtr
  let pl = logvar.basePtr
  let pr = result.basePtr
  let n = mu.numel
  for i in 0..<n:
    let lv = float64(pl[i])
    let m = float64(pm[i])
    pr[i] = Scalar(0.5 * (exp(lv) + m * m - 1.0 - lv))

proc klDiagNormal*(mu, logvar: Tensor; freeBits = 0.0'f32): Tensor =
  ## KL(q(z|x) ‖ N(0,I)) scalaire [1].
  ## Sans free bits : moyenne batch de la somme sur le latent
  ## (= moyenne de tous les termes élément-wise × dim, via mean * D si rank-2).
  ## Avec freeBits > 0 : pour chaque dim, max(mean_batch(kl_nd), freeBits), puis somme.
  doAssert mu.shape == logvar.shape, "klDiagNormal: formes identiques"
  doAssert mu.shape.len == 2, "klDiagNormal: attend [N, D]"
  let N = mu.shape[0]
  let D = mu.shape[1]
  let terms = klElementTerms(mu, logvar)
  var value: Scalar
  if freeBits <= 0:
    var acc: float64 = 0
    let pt = terms.basePtr
    let n = terms.numel
    for i in 0..<n: acc += float64(pt[i])
    value = Scalar(acc / float64(N))  # sum_D mean_N
  else:
    var acc: float64 = 0
    let pt = terms.basePtr
    for d in 0..<D:
      var s: float64 = 0
      for n in 0..<N:
        s += float64(pt[n * D + d])
      let meanD = s / float64(N)
      acc += max(meanD, float64(freeBits))
    value = Scalar(acc)

  result = full([1], value)
  if isGradEnabled() and (mu.requiresGrad or logvar.requiresGrad):
    let pmu = mu
    let plv = logvar
    let fb = freeBits
    let nn = N
    let dd = D
    makeParallelOp(result, @[mu, logvar], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      let scale = g.basePtr[0]
      let pm = pmu.basePtr
      let pl = plv.basePtr
      if fb <= 0:
        let invN = scale / Scalar(nn)
        if pmu.requiresGrad:
          var gmu = empty(pmu.shape)
          let pg = gmu.basePtr
          for i in 0..<pmu.numel:
            pg[i] = invN * pm[i]  # ∂/∂μ (0.5(μ²+…)) = μ ; * scale/N
          emit(pmu, gmu)
        if plv.requiresGrad:
          var glv = empty(plv.shape)
          let pg = glv.basePtr
          for i in 0..<plv.numel:
            let lv = float64(pl[i])
            # ∂/∂logvar 0.5(exp(lv)+…-lv) = 0.5*(exp(lv)-1)
            pg[i] = invN * Scalar(0.5 * (exp(lv) - 1.0))
          emit(plv, glv)
      else:
        # Free bits : gradient nul sur les dims sous le plancher.
        var active = newSeq[bool](dd)
        for d in 0..<dd:
          var s: float64 = 0
          for n in 0..<nn:
            let lv = float64(pl[n * dd + d])
            let m = float64(pm[n * dd + d])
            s += 0.5 * (exp(lv) + m * m - 1.0 - lv)
          active[d] = (s / float64(nn)) > float64(fb)
        let invN = scale / Scalar(nn)
        if pmu.requiresGrad:
          var gmu = empty(pmu.shape)
          let pg = gmu.basePtr
          for n in 0..<nn:
            for d in 0..<dd:
              let i = n * dd + d
              pg[i] = if active[d]: invN * pm[i] else: 0
          emit(pmu, gmu)
        if plv.requiresGrad:
          var glv = empty(plv.shape)
          let pg = glv.basePtr
          for n in 0..<nn:
            for d in 0..<dd:
              let i = n * dd + d
              if active[d]:
                let lv = float64(pl[i])
                pg[i] = invN * Scalar(0.5 * (exp(lv) - 1.0))
              else:
                pg[i] = 0
          emit(plv, glv))

proc reconLoss*(recon, target: Tensor; kind: ReconKind): Tensor =
  case kind
  of rkMSE: mseLoss(recon, target)
  of rkBCE: bceLoss(recon, target)
  of rkBCElogits: bceLogitsLoss(recon, target)

proc elboLoss*(recon, target, mu, logvar: Tensor;
               reconKind = rkMSE;
               beta = 1.0'f32;
               freeBits = 0.0'f32): Tensor =
  ## Minimise −ELBO ≈ reconstruction + β · KL.
  let rec = reconLoss(recon, target, reconKind)
  let kl = klDiagNormal(mu, logvar, freeBits)
  if beta == 1.0'f32:
    result = rec + kl
  elif beta == 0.0'f32:
    result = rec
  else:
    result = rec + (kl * beta)
