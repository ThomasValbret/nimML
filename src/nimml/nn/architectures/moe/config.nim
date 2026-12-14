## MoE configuration (Mixture-of-Experts FFN).
from ../../layers/feedforward import FfnKind, ffGelu

export FfnKind

type
  MoeConfig* = object
    d*, hidden*: int
    nExperts*: int
    topK*: int                 ## 1..nExperts
    ffn*: FfnKind              ## default ffGelu
    capacityFactor*: float64   ## <=0 ⇒ unlimited (no drop)
    auxCoef*: float64          ## coefficient for Switch-style LB loss
    zLossCoef*: float64        ## 0 ⇒ off
    routerNoise*: float64      ## σ Gaussian noise in train; 0 = no noise
    sharedExpert*: bool        ## +1 always-on FFN
    normalizeTopK*: bool       ## renormalize weights over the k (default true)

proc moeCheck*(ok: bool, msg: string) {.inline.} =
  if not ok: raise newException(ValueError, "moe: " & msg)

proc finiteNonNeg(x: float64): bool {.inline.} =
  ## Reject NaN and -Inf; +Inf also rejected via `x < Inf` style check.
  x >= 0.0 and x == x and x < 1.0e300

proc validateMoeConfig*(cfg: MoeConfig) =
  moeCheck(cfg.d > 0 and cfg.hidden > 0, "d/hidden must be > 0")
  moeCheck(cfg.nExperts > 0, "nExperts must be > 0")
  moeCheck(cfg.topK >= 1 and cfg.topK <= cfg.nExperts,
           "topK must be in 1..nExperts")
  moeCheck(finiteNonNeg(cfg.routerNoise), "routerNoise must be finite >= 0")
  moeCheck(cfg.capacityFactor == cfg.capacityFactor, "capacityFactor NaN")
  moeCheck(finiteNonNeg(cfg.auxCoef), "auxCoef must be finite >= 0")
  moeCheck(finiteNonNeg(cfg.zLossCoef), "zLossCoef must be finite >= 0")

proc moeConfig*(d, hidden, nExperts: int; topK = 1;
                ffn = ffGelu): MoeConfig =
  ## Defaults: unlimited capacity, no aux/z-loss/noise, no shared expert,
  ## normalize top-k weights.
  result = MoeConfig(
    d: d, hidden: hidden, nExperts: nExperts, topK: topK, ffn: ffn,
    capacityFactor: 0.0, auxCoef: 0.0, zLossCoef: 0.0, routerNoise: 0.0,
    sharedExpert: false, normalizeTopK: true)
  validateMoeConfig(result)
