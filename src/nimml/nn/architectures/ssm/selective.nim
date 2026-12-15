## Paramètres sélectifs (Δ, B, C dépendant de l'entrée) — helpers bas niveau.
## Les projections Linear sont des SeqLinear / Dense au niveau bloc (lot S3).
import std/math
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
import ./discretize
import ./config

proc resolveScanKind*(cfg: SsmConfig; tLen: int; training: bool): SsmScanKind =
  ## Decode / eval courte → séquentiel ; train long → parallèle si auto.
  case cfg.scan
  of sskSequential, sskParallel:
    cfg.scan
  of sskAuto:
    if training and tLen >= cfg.parallelThresh: sskParallel
    else: sskSequential

proc softplusDelta*(raw, delta: Tensor; dtMin, dtMax: Scalar) =
  ## delta = clamp(softplus(raw), dtMin, dtMax). Layouts identiques, contigus.
  doAssert raw.shape == delta.shape
  doAssert raw.isContiguous and delta.isContiguous
  let n = raw.numel
  let pR = raw.basePtr
  let pD = delta.basePtr
  parallelForWork(n,(if sameBuffer(raw,delta): 0.0 else: float64(n)*8.0),
    proc(lo,hi:int) {.gcsafe.} =
      for i in lo..<hi:
        var v = softplusScalar(pR[i])
        clampDelta(v, dtMin, dtMax)
        pD[i] = v)

proc initALog*(aLog: Tensor; dtMin, dtMax: Scalar) =
  ## Init type S4D-Real : A_log tel que softplus-range couvre dt≈[dtMin,dtMax].
  ## Remplit aLog [D,N] avec des valeurs stables (négatif après aFromLog).
  doAssert aLog.shape.len == 2 and aLog.isContiguous
  let D = aLog.shape[0]
  let N = aLog.shape[1]
  let p = aLog.basePtr
  # log-space uniform dans un intervalle qui donne |A| raisonnable
  let lo = ln(dtMin) - ln(Scalar(N))
  let hi = ln(dtMax)
  for d in 0..<D:
    for n in 0..<N:
      let u = if N == 1: Scalar(0.5)
              else: Scalar(n) / Scalar(N - 1)
      p[d * N + n] = lo + (hi - lo) * u

proc selectiveBroadcastB*(
    bIn, bOut: Tensor; dModel: int) =
  ## bIn [B,T,N] → déjà le layout sélectif partagé ; no-op copy si besoin.
  ## Conservé pour symétrie API avec dModel (utilisé au bloc).
  discard dModel
  doAssert bIn.shape == bOut.shape
  if bIn != bOut:
    bOut.copyInto(bIn)
