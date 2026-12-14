## MoE auxiliary load-balancing loss + optional z-loss (router regularization).
import std/math
import ../../../core/[alloc, tensor]
import ./config
import ./router

proc switchAuxLoss*(f, pMean: openArray[float64]; auxCoef: float64): float64 =
  ## L_aux = α · E · Σ fᵢ Pᵢ
  moeCheck(f.len == pMean.len and f.len > 0, "aux: f/P length")
  if auxCoef == 0.0: return 0.0
  let E = float64(f.len)
  var s = 0.0
  for i in 0..<f.len:
    s += f[i] * pMean[i]
  auxCoef * E * s

proc zLossFromLogits*(logits: Tensor; zCoef: float64): float64 =
  ## L_z = β · mean_n (logsumexp(logits_n))²
  moeCheck(logits != nil and logits.shape.len == 2, "zLoss: [N,E]")
  if zCoef == 0.0: return 0.0
  let N = logits.shape[0]
  let E = logits.shape[1]
  if N == 0: return 0.0
  let p = logits.contiguous.basePtr
  var acc = 0.0
  for n in 0..<N:
    var m = -1e30
    for e in 0..<E:
      let v = float64(p[n * E + e])
      if v > m: m = v
    var s = 0.0
    for e in 0..<E:
      s += exp(float64(p[n * E + e]) - m)
    let lse = ln(s) + m
    acc += lse * lse
  zCoef * acc / float64(N)

proc addSoftmaxGrad*(gLogits, probs: Tensor; gProbs: Tensor) =
  ## gLogits += softmax_jacobian^T · gProbs (accumulate).
  moeCheck(gLogits.shape == probs.shape and gProbs.shape == probs.shape,
           "softmax grad shapes")
  let N = probs.shape[0]
  let E = probs.shape[1]
  let pp = probs.contiguous.basePtr
  let gp = gProbs.contiguous.basePtr
  let gl = gLogits.basePtr
  for n in 0..<N:
    var dot: Scalar = 0
    for e in 0..<E:
      dot += gp[n * E + e] * pp[n * E + e]
    for e in 0..<E:
      gl[n * E + e] = gl[n * E + e] + pp[n * E + e] * (gp[n * E + e] - dot)

proc topKWeightToProbGrad*(gW: Tensor; route: MoeRouterResult;
                           normalizeTopK: bool; gProbs: Tensor) =
  ## Map ∂L/∂w (top-k slots) into ∂L/∂probs (full E), then caller does softmax Jacobian.
  moeCheck(gW.shape.len == 2 and route.probs.shape.len == 2, "w→p shapes")
  let N = gW.shape[0]
  let topK = gW.shape[1]
  let E = route.probs.shape[1]
  moeCheck(route.topIdx.len == N * topK, "w→p topIdx")
  gProbs.fill(0.0)
  let gwp = gW.contiguous.basePtr
  let gpp = gProbs.basePtr
  let pp = route.probs.contiguous.basePtr
  for n in 0..<N:
    if not normalizeTopK:
      for slot in 0..<topK:
        let e = int(route.topIdx[n * topK + slot])
        gpp[n * E + e] = gpp[n * E + e] + gwp[n * topK + slot]
    else:
      var S: Scalar = 0
      for slot in 0..<topK:
        let e = int(route.topIdx[n * topK + slot])
        S += pp[n * E + e]
      let invS = if S > 0: 1.0'f32 / S else: 0.0'f32
      let invS2 = invS * invS
      for slot in 0..<topK:
        let eS = int(route.topIdx[n * topK + slot])
        let gWs = gwp[n * topK + slot]
        let pS = pp[n * E + eS]
        for r in 0..<topK:
          let eR = int(route.topIdx[n * topK + r])
          let d =
            if eR == eS: invS - pS * invS2
            else: -pS * invS2
          gpp[n * E + eR] = gpp[n * E + eR] + gWs * d

proc addAuxRouterGrad*(gLogits, probs: Tensor; f: openArray[float64];
                       auxCoef: float64) =
  ## Accumulate ∂L_aux/∂logits with L_aux = α E Σ fᵢ Pᵢ (f discrete, P = mean softmax).
  ## ∂L/∂Pᵢ = α E fᵢ ⇒ ∂L/∂probs[n,i] = (α E fᵢ) / N, then softmax Jacobian.
  if auxCoef == 0.0: return
  let N = probs.shape[0]
  let E = probs.shape[1]
  moeCheck(f.len == E and N > 0, "aux grad dims")
  let gProbs = zeros([N, E])
  let gpp = gProbs.basePtr
  let scale = Scalar(auxCoef * float64(E) / float64(N))
  for n in 0..<N:
    for e in 0..<E:
      gpp[n * E + e] = scale * Scalar(f[e])
  addSoftmaxGrad(gLogits, probs, gProbs)

proc addZLossRouterGrad*(gLogits, probs, logits: Tensor; zCoef: float64) =
  ## ∂/∂logits_j (mean lse²) = (2/N) · lse · softmax_j
  if zCoef == 0.0: return
  let N = logits.shape[0]
  let E = logits.shape[1]
  if N == 0: return
  let lp = logits.contiguous.basePtr
  let pp = probs.contiguous.basePtr
  let gl = gLogits.basePtr
  let coef = Scalar(2.0 * zCoef / float64(N))
  for n in 0..<N:
    var m = -1e30'f32
    for e in 0..<E:
      let v = lp[n * E + e]
      if v > m: m = v
    var s: Scalar = 0
    for e in 0..<E:
      s += Scalar(exp(float64(lp[n * E + e] - m)))
    let lse = Scalar(ln(float64(s))) + m
    let scale = coef * lse
    for e in 0..<E:
      gl[n * E + e] = gl[n * E + e] + scale * pp[n * E + e]
