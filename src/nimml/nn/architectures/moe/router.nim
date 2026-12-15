## MoE router: optional Gaussian noise, softmax, top-k selection.
## Uses ExecutionContext RNG streams for reproducible noisy routing.
import ../../../core/[alloc, tensor]
import ../../../ops/losses
import ../../../parallel/pool
import ../../../data/rng
import ../../../runtime/execution_context
import ./config

export config

const NegBigRouter = -1e30'f32

## Stable stream id for router noise ("moe.router" fingerprint).
const MoeRouterStreamId* = 0x6D6F652E726F7574'u64

type
  MoeRouterResult* = object
    logits*: Tensor          ## [N, E] after optional noise
    probs*: Tensor           ## [N, E] softmax
    topIdx*: seq[int32]      ## length N * topK, row-major
    topW*: Tensor            ## [N, topK]

proc addRouterNoise*(logits: Tensor; sigma: float64; rng: Rng) =
  ## In-place: logits += sigma * Normal(0,1). No-op if sigma == 0.
  moeCheck(logits != nil and logits.shape.len == 2, "noise: logits [N,E]")
  moeCheck(rng != nil or sigma == 0.0, "noise: rng required when sigma > 0")
  if sigma == 0.0: return
  let s = Scalar(sigma)
  let p = logits.basePtr
  for i in 0..<logits.numel:
    p[i] = p[i] + s * rng.normal()

proc copyLogits*(logits: Tensor): Tensor =
  ## Contiguous copy for mutation (noise) without aliasing the caller's buffer.
  moeCheck(logits != nil and logits.shape.len == 2, "copyLogits: [N,E]")
  result = empty(logits.shape)
  result.copyInto(logits.contiguous)

proc selectTopK*(probs: Tensor; topK: int; normalize = true):
    tuple[idx: seq[int32], weights: Tensor] =
  ## Per-row top-k over experts. Ties break toward lower expert index.
  moeCheck(probs != nil and probs.shape.len == 2, "topK: probs [N,E]")
  let N = probs.shape[0]
  let E = probs.shape[1]
  moeCheck(topK >= 1 and topK <= E, "topK out of range")
  var idx = newSeq[int32](N * topK)
  let w = empty([N, topK])
  let pc = probs.contiguous
  let pp = pc.basePtr
  let wp = w.basePtr
  parallelForWork(N,float64(N)*float64(E)*float64(topK),proc(lo,hi:int) {.gcsafe.} =
    var used = newSeq[bool](E)
    for n in lo..<hi:
      for e in 0..<E: used[e]=false
      var rowSum: Scalar = 0
      for slot in 0..<topK:
        var best = -1
        var bestV = NegBigRouter
        for e in 0..<E:
          if used[e]: continue
          let v = pp[n * E + e]
          if best < 0 or v > bestV or (v == bestV and e < best):
            best = e
            bestV = v
        moeCheck(best >= 0, "topK: empty expert set")
        used[best] = true
        idx[n * topK + slot] = int32(best)
        wp[n * topK + slot] = bestV
        rowSum += bestV
      if normalize:
        let inv =
          if rowSum > 0: 1.0'f32 / rowSum
          else: 0.0'f32
        for slot in 0..<topK:
          wp[n * topK + slot] = wp[n * topK + slot] * inv
  )
  (idx, w)

proc routeFromLogits*(logits: Tensor; topK: int; normalizeTopK = true):
    MoeRouterResult =
  ## Softmax + top-k on existing logits (no noise).
  moeCheck(logits != nil and logits.shape.len == 2, "route: logits [N,E]")
  let E = logits.shape[1]
  moeCheck(topK >= 1 and topK <= E, "route: topK out of range")
  result.logits = logits.contiguous
  result.probs = softmax(result.logits)
  let pair = selectTopK(result.probs, topK, normalizeTopK)
  result.topIdx = pair.idx
  result.topW = pair.weights

proc routeTokens*(logits: Tensor; topK: int; normalizeTopK = true;
                  noiseSigma = 0.0; training = false;
                  rng: Rng = nil): MoeRouterResult =
  ## Copy logits, optionally add train-time Gaussian noise, then softmax + top-k.
  var work = copyLogits(logits)
  if training and noiseSigma > 0.0:
    let r =
      if rng != nil: rng
      else: currentExecutionContext().rngStream(MoeRouterStreamId)
    addRouterNoise(work, noiseSigma, r)
  routeFromLogits(work, topK, normalizeTopK)

proc routeTokens*(logits: Tensor; cfg: MoeConfig; training = false;
                  rng: Rng = nil): MoeRouterResult =
  ## Config-driven routing (uses cfg.topK / normalizeTopK / routerNoise).
  validateMoeConfig(cfg)
  moeCheck(logits != nil and logits.shape.len == 2, "route: logits [N,E]")
  moeCheck(logits.shape[1] == cfg.nExperts, "route: E mismatch vs cfg.nExperts")
  routeTokens(logits, cfg.topK, cfg.normalizeTopK, cfg.routerNoise, training, rng)

proc meanExpertProbs*(probs: Tensor): seq[float64] =
  ## Pᵢ = mean over tokens of softmax probability for expert i (for LB loss).
  moeCheck(probs != nil and probs.shape.len == 2, "meanExpertProbs: [N,E]")
  let N = probs.shape[0]
  let E = probs.shape[1]
  result = newSeq[float64](E)
  if N == 0: return
  let pc = probs.contiguous
  let pp = pc.basePtr
  let invN = 1.0 / float64(N)
  for n in 0..<N:
    for e in 0..<E:
      result[e] += float64(pp[n * E + e]) * invN
