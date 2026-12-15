## MoE CPU dispatch/combine: group tokens per expert, gather/scatter (no token loops × GEMM).
import ../../../core/[alloc, tensor]
import ./config
import ./router

type
  MoeDispatch* = object
    nTokens*: int
    topK*: int
    nExperts*: int
    expertCount*: seq[int]     ## length E
    offsets*: seq[int]         ## length E+1 exclusive scan
    tokenPerm*: seq[int32]     ## length totalSlots; token index
    slotOf*: seq[int32]        ## top-k slot 0..k-1
    weight*: seq[Scalar]       ## combine weight (0 if dropped)
    dropped*: seq[bool]        ## length N*topK
    capacity*: int             ## per-expert cap used
    nDropped*: int

proc expertCapacity*(nTokens, topK, nExperts: int; capacityFactor: float64): int =
  ## Tokens admitted per expert. capacityFactor <= 0 ⇒ unlimited.
  moeCheck(nTokens >= 0 and topK > 0 and nExperts > 0, "capacity dims")
  if capacityFactor <= 0.0:
    return nTokens * topK  # hard upper bound (all slots to one expert)
  let raw = capacityFactor * float64(nTokens) * float64(topK) / float64(nExperts)
  result = int(raw + 0.999999999)  # ceil
  if result < 1: result = 1

proc buildDispatch*(route: MoeRouterResult; nExperts: int;
                    capacityFactor = 0.0): MoeDispatch =
  ## Assign accepted (token, expert, weight) slots; drop when expert is full.
  moeCheck(route.probs != nil and route.probs.shape.len == 2, "dispatch: probs")
  let N = route.probs.shape[0]
  let E = nExperts
  moeCheck(route.probs.shape[1] == E, "dispatch: E mismatch")
  let topK = route.topW.shape[1]
  moeCheck(route.topIdx.len == N * topK, "dispatch: topIdx len")
  result.nTokens = N
  result.topK = topK
  result.nExperts = E
  result.capacity = expertCapacity(N, topK, E, capacityFactor)
  result.expertCount = newSeq[int](E)
  result.dropped = newSeq[bool](N * topK)
  result.nDropped = 0
  let wc = route.topW.contiguous
  let wp = wc.basePtr
  # First pass: decide acceptance in token order (deterministic).
  var accept = newSeq[bool](N * topK)
  for n in 0..<N:
    for slot in 0..<topK:
      let flat = n * topK + slot
      let e = int(route.topIdx[flat])
      moeCheck(e >= 0 and e < E, "dispatch: expert id")
      if result.expertCount[e] < result.capacity:
        inc result.expertCount[e]
        accept[flat] = true
      else:
        result.dropped[flat] = true
        inc result.nDropped
        accept[flat] = false
  result.offsets = newSeq[int](E + 1)
  for e in 0..<E:
    result.offsets[e + 1] = result.offsets[e] + result.expertCount[e]
  let total = result.offsets[E]
  result.tokenPerm = newSeq[int32](total)
  result.slotOf = newSeq[int32](total)
  result.weight = newSeq[Scalar](total)
  var cursor = result.offsets  # copy starting offsets as write heads
  for n in 0..<N:
    for slot in 0..<topK:
      let flat = n * topK + slot
      if not accept[flat]: continue
      let e = int(route.topIdx[flat])
      let pos = cursor[e]
      result.tokenPerm[pos] = int32(n)
      result.slotOf[pos] = int32(slot)
      result.weight[pos] = wp[flat]
      inc cursor[e]

proc gatherExpertInput*(xFlat: Tensor; disp: MoeDispatch; expert: int): Tensor =
  ## [nₑ, D] rows gathered from xFlat [N, D] for one expert (nil if empty).
  moeCheck(xFlat != nil and xFlat.shape.len == 2, "gather: xFlat [N,D]")
  let nE = disp.expertCount[expert]
  if nE == 0: return nil
  let D = xFlat.shape[1]
  result = empty([nE, D])
  let xc = xFlat.contiguous
  let xp = xc.basePtr
  let rp = result.basePtr
  let base = disp.offsets[expert]
  for i in 0..<nE:
    let t = int(disp.tokenPerm[base + i])
    for d in 0..<D:
      rp[i * D + d] = xp[t * D + d]

proc tokensAsSeq*(x2: Tensor): Tensor =
  ## [n, D] → [n, 1, D] for FeedForwardLayer (expects rank-3 sequences).
  moeCheck(x2 != nil and x2.shape.len == 2, "tokensAsSeq: [n,D]")
  x2.reshape([x2.shape[0], 1, x2.shape[1]])

proc seqAsTokens*(x3: Tensor): Tensor =
  ## [n, 1, D] → [n, D]
  moeCheck(x3 != nil and x3.shape.len == 3 and x3.shape[1] == 1, "seqAsTokens")
  x3.reshape([x3.shape[0], x3.shape[2]])

proc combineExpertOutput*(yFlat: Tensor; yExpert: Tensor; disp: MoeDispatch;
                          expert: int) =
  ## yFlat[t] += w * yExpert[local] for tokens of this expert.
  if yExpert == nil or disp.expertCount[expert] == 0: return
  moeCheck(yFlat.shape.len == 2 and yExpert.shape.len == 2, "combine shapes")
  let D = yFlat.shape[1]
  moeCheck(yExpert.shape[1] == D, "combine D")
  let nE = disp.expertCount[expert]
  moeCheck(yExpert.shape[0] == nE, "combine nE")
  let yp = yFlat.basePtr
  let ec = yExpert.contiguous
  let ep = ec.basePtr
  let base = disp.offsets[expert]
  for i in 0..<nE:
    let t = int(disp.tokenPerm[base + i])
    let w = disp.weight[base + i]
    for d in 0..<D:
      yp[t * D + d] = yp[t * D + d] + w * ep[i * D + d]

proc scatterExpertGrad*(gyFlat: Tensor; disp: MoeDispatch; expert: int): Tensor =
  ## Build [nₑ, D] = w * gyFlat[t] for expert backward.
  let nE = disp.expertCount[expert]
  if nE == 0: return nil
  let D = gyFlat.shape[1]
  result = empty([nE, D])
  let gc = gyFlat.contiguous
  let gp = gc.basePtr
  let rp = result.basePtr
  let base = disp.offsets[expert]
  for i in 0..<nE:
    let t = int(disp.tokenPerm[base + i])
    let w = disp.weight[base + i]
    for d in 0..<D:
      rp[i * D + d] = w * gp[t * D + d]

proc scatterAddTokens*(gxFlat: Tensor; dxExpert: Tensor; disp: MoeDispatch;
                       expert: int) =
  ## gxFlat[t] += dxExpert[local]
  if dxExpert == nil or disp.expertCount[expert] == 0: return
  let D = gxFlat.shape[1]
  let nE = disp.expertCount[expert]
  let xp = gxFlat.basePtr
  let dc = dxExpert.contiguous
  let dp = dc.basePtr
  let base = disp.offsets[expert]
  for i in 0..<nE:
    let t = int(disp.tokenPerm[base + i])
    for d in 0..<D:
      xp[t * D + d] = xp[t * D + d] + dp[i * D + d]

proc weightGrads*(gyFlat: Tensor; yExpert: Tensor; disp: MoeDispatch;
                  expert: int; gW: Tensor) =
  ## gW[t, slot] += dot(gy[t], yExpert[local]) for this expert's slots.
  if yExpert == nil or disp.expertCount[expert] == 0: return
  let D = gyFlat.shape[1]
  let topK = disp.topK
  let gc = gyFlat.contiguous
  let gp = gc.basePtr
  let ec = yExpert.contiguous
  let ep = ec.basePtr
  let wp = gW.basePtr
  let base = disp.offsets[expert]
  let nE = disp.expertCount[expert]
  for i in 0..<nE:
    let t = int(disp.tokenPerm[base + i])
    let slot = int(disp.slotOf[base + i])
    var acc: Scalar = 0
    for d in 0..<D:
      acc += gp[t * D + d] * ep[i * D + d]
    wp[t * topK + slot] = wp[t * topK + slot] + acc

proc assignmentFractions*(disp: MoeDispatch): seq[float64] =
  ## fᵢ = (tokens assigned to i) / (N · topK). Dropped slots excluded from numerator.
  let denom = float64(disp.nTokens * disp.topK)
  result = newSeq[float64](disp.nExperts)
  if denom <= 0: return
  for e in 0..<disp.nExperts:
    result[e] = float64(disp.expertCount[e]) / denom
