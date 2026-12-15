## MoeFfnLayer — Mixture-of-Experts FFN with LayerCtx (no runtime state on the layer).
import ../../../core/[tensor, alloc]
import ../../../parallel/pool
import ../../../runtime/execution_context
import ../../layer
import ../../transformer_ops
import ../../layers/feedforward
import ./config
import ./router
import ./dispatch
import ./aux_loss

type
  MoeCtx* = ref object of LayerCtx
    inShape*: seq[int]
    xFlat*: Tensor              ## [N, D]
    route*: MoeRouterResult
    disp*: MoeDispatch
    expertOut*: seq[Tensor]     ## [nₑ, D] or nil
    sharedOut*: Tensor          ## [N, D] or nil
    auxLoss*: float64
    zLoss*: float64

  MoeFfnLayer* = ref object of Layer
    cfg*: MoeConfig
    router*: SeqLinearLayer
    experts*: seq[FeedForwardLayer]
    shared*: FeedForwardLayer   ## nil if off

proc flattenTokens*(x: Tensor; d: int): tuple[flat: Tensor, shape: seq[int]] =
  moeCheck(x != nil, "flatten: nil input")
  if x.shape.len == 2:
    moeCheck(x.shape[1] == d, "flatten: D mismatch (2D)")
    return (x.contiguous, x.shape)
  moeCheck(x.shape.len == 3 and x.shape[2] == d, "flatten: expected [B,T,D]")
  let N = x.shape[0] * x.shape[1]
  (x.contiguous.reshape([N, d]), x.shape)

proc unflattenTokens*(flat: Tensor; shape: openArray[int]): Tensor =
  moeCheck(flat != nil and flat.shape.len == 2, "unflatten: flat [N,D]")
  if shape.len == 2:
    moeCheck(flat.shape == @shape, "unflatten: 2D shape")
    return flat
  moeCheck(shape.len == 3 and shape[2] == flat.shape[1], "unflatten: 3D")
  moeCheck(shape[0] * shape[1] == flat.shape[0], "unflatten: N")
  flat.reshape(@shape)

proc moeFfn*(cfg: MoeConfig; name = "moeFfn"): MoeFfnLayer =
  validateMoeConfig(cfg)
  result = MoeFfnLayer(name: name, training: true, cfg: cfg)
  result.router = seqLinear(cfg.d, cfg.nExperts, "router")
  attach(result, result.router)
  result.experts = newSeq[FeedForwardLayer](cfg.nExperts)
  for e in 0..<cfg.nExperts:
    let ex = feedForward(cfg.d, cfg.hidden, cfg.ffn)
    ex.name = "expert" & $e
    result.experts[e] = ex
    attach(result, ex)
  if cfg.sharedExpert:
    result.shared = feedForward(cfg.d, cfg.hidden, cfg.ffn)
    result.shared.name = "shared"
    attach(result, result.shared)

proc syncChildren(l: MoeFfnLayer) =
  l.router.training = l.training
  for ex in l.experts:
    ex.training = l.training
  if l.shared != nil:
    l.shared.training = l.training

proc expertJobs(l: MoeFfnLayer; disp: MoeDispatch): seq[int] =
  for e in 0..<disp.nExperts:
    if disp.expertCount[e]>0: result.add(e)

proc expertWork(l: MoeFfnLayer; disp: MoeDispatch; jobs: seq[int]): float64 =
  ## The public child fields can be tied or replaced. Never run experts
  ## concurrently when child layers or parameter/gradient storage overlap,
  ## when arbitrary quant overlays are installed, or under a tight budget.
  if jobs.len < 2 or parallelCapacity() <= 1 or currentExecutionContext().memoryLimit>0:
    return 0
  var seenLayers: seq[Layer]
  var seenBuffers: seq[Tensor]
  for e in jobs:
    let ex=l.experts[e]
    if ex==nil or feedForwardUsesQuant(ex): return 0
    var childLayers: seq[Layer] = @[Layer(ex), Layer(ex.up), Layer(ex.down)]
    if ex.gate!=nil: childLayers.add(Layer(ex.gate))
    var own: seq[Tensor]
    for child in childLayers:
      if child==nil or child in seenLayers: return 0
      seenLayers.add(child)
      for tensor in child.params & child.grads:
        if tensor==nil: continue
        for other in seenBuffers:
          if sameBuffer(tensor,other): return 0
        own.add(tensor)
    seenBuffers.add(own)
    result+=float64(disp.expertCount[e])*float64(l.cfg.d)*float64(l.cfg.hidden)*2.0

proc lastAuxLoss*(ctx: MoeCtx): float64 {.inline.} =
  ## Scalar for logging: aux + z (already scaled by coefficients).
  ctx.auxLoss + ctx.zLoss

proc moeAuxLoss*(l: MoeFfnLayer; ctx: LayerCtx): float64 =
  discard l
  lastAuxLoss(MoeCtx(ctx))

proc forwardMoeCtx(l: MoeFfnLayer; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  validateMoeConfig(l.cfg)
  syncChildren(l)
  let pair = flattenTokens(x, l.cfg.d)
  let xFlat = pair.flat
  let ctx = MoeCtx(inShape: pair.shape, xFlat: xFlat)
  let logits = forward(l.router, xFlat)
  ctx.route = routeTokens(logits, l.cfg, l.training)
  ctx.disp = buildDispatch(ctx.route, l.cfg.nExperts, l.cfg.capacityFactor)
  ctx.expertOut = newSeq[Tensor](l.cfg.nExperts)
  var yFlat = zeros([xFlat.shape[0], l.cfg.d])
  let jobs=expertJobs(l,ctx.disp)
  let work=expertWork(l,ctx.disp,jobs)
  if work<65536.0:
    for e in jobs:
      let xin=gatherExpertInput(xFlat,ctx.disp,e)
      l.experts[e].training=l.training
      ctx.expertOut[e]=seqAsTokens(forward(l.experts[e],tokensAsSeq(xin)))
      combineExpertOutput(yFlat,ctx.expertOut[e],ctx.disp,e)
  else:
    parallelForWork(jobs.len,work,
      proc(lo,hi:int) {.gcsafe.} =
        # FFN projections are deterministic, each job owns its child caches.
        {.cast(gcsafe).}:
          for i in lo..<hi:
            let e=jobs[i]
            let xin=gatherExpertInput(xFlat,ctx.disp,e)
            l.experts[e].training=l.training
            ctx.expertOut[e]=seqAsTokens(forward(l.experts[e],tokensAsSeq(xin)))
    )
    # A token can route to several experts. Combine in original expert order.
    for e in jobs:
      combineExpertOutput(yFlat,ctx.expertOut[e],ctx.disp,e)
  if l.shared != nil:
    l.shared.training = l.training
    # Shared sees the full sequence layout when rank-3, else [N,1,D].
    let sharedIn =
      if pair.shape.len == 3: x
      else: tokensAsSeq(xFlat)
    let sOut = forward(l.shared, sharedIn)
    ctx.sharedOut =
      if pair.shape.len == 3: flattenTokens(sOut, l.cfg.d).flat
      else: seqAsTokens(sOut)
    let yp = yFlat.basePtr
    let sp = ctx.sharedOut.contiguous.basePtr
    for i in 0..<yFlat.numel:
      yp[i] = yp[i] + sp[i]
  let f = assignmentFractions(ctx.disp)
  let pMean = meanExpertProbs(ctx.route.probs)
  ctx.auxLoss = switchAuxLoss(f, pMean, l.cfg.auxCoef)
  ctx.zLoss = zLossFromLogits(ctx.route.logits, l.cfg.zLossCoef)
  (unflattenTokens(yFlat, pair.shape), LayerCtx(ctx))

proc rebuildExpertCaches(l: MoeFfnLayer; c: MoeCtx) =
  ## Child FFN/SeqLinear still stash train caches on the layer. Rebuild from
  ## MoeCtx so deferred Autograd (two forwards) stays correct until those
  ## children migrate to LayerCtx.
  let wantTrain = l.training
  l.training = true
  syncChildren(l)
  try:
    discard forward(l.router, c.xFlat)
    let jobs=expertJobs(l,c.disp)
    parallelForWork(jobs.len,expertWork(l,c.disp,jobs),
      proc(lo,hi:int) {.gcsafe.} =
        {.cast(gcsafe).}:
          for i in lo..<hi:
            let e=jobs[i]
            let xin=gatherExpertInput(c.xFlat,c.disp,e)
            discard forward(l.experts[e],tokensAsSeq(xin))
    )
    if l.shared != nil:
      let sharedIn =
        if c.inShape.len == 3: unflattenTokens(c.xFlat, c.inShape)
        else: tokensAsSeq(c.xFlat)
      discard forward(l.shared, sharedIn)
  finally:
    l.training=wantTrain
    syncChildren(l)

proc backwardMoeCtx(l: MoeFfnLayer; ctx: LayerCtx; gy: Tensor): Tensor =
  let c = MoeCtx(ctx)
  rebuildExpertCaches(l, c)
  let gyFlat = flattenTokens(gy, l.cfg.d).flat
  var gxFlat = zeros([c.xFlat.shape[0], l.cfg.d])
  if l.shared != nil and c.sharedOut != nil:
    let gyShared =
      if c.inShape.len == 3: unflattenTokens(gyFlat, c.inShape)
      else: tokensAsSeq(gyFlat)
    let dxS = backward(l.shared, gyShared)
    let dxFlat =
      if c.inShape.len == 3: flattenTokens(dxS, l.cfg.d).flat
      else: seqAsTokens(dxS)
    let xp = gxFlat.basePtr
    let dp = dxFlat.contiguous.basePtr
    for i in 0..<gxFlat.numel:
      xp[i] = xp[i] + dp[i]
  let topK = l.cfg.topK
  let gW = zeros([c.disp.nTokens, topK])
  let jobs=expertJobs(l,c.disp)
  let work=expertWork(l,c.disp,jobs)
  if work < 65536.0:
    # Preserve serial fallback for shared storage and small workloads.
    for e in jobs:
      weightGrads(gyFlat,c.expertOut[e],c.disp,e,gW)
      let gYe=scatterExpertGrad(gyFlat,c.disp,e)
      let dx3=backward(l.experts[e],tokensAsSeq(gYe))
      scatterAddTokens(gxFlat,seqAsTokens(dx3),c.disp,e)
  else:
    var dxs=newSeq[Tensor](jobs.len)
    parallelForWork(jobs.len,work,proc(lo,hi:int) {.gcsafe.} =
      {.cast(gcsafe).}:
        for i in lo..<hi:
          let e=jobs[i]
          # Each (token,slot) belongs to one expert.
          weightGrads(gyFlat,c.expertOut[e],c.disp,e,gW)
          let gYe=scatterExpertGrad(gyFlat,c.disp,e)
          dxs[i]=seqAsTokens(backward(l.experts[e],tokensAsSeq(gYe)))
    )
    for i,e in jobs:
      scatterAddTokens(gxFlat,dxs[i],c.disp,e)
  # Router: combine-weight grads + aux/z-loss grads → logits → dx
  let gProbs = zeros(c.route.probs.shape)
  topKWeightToProbGrad(gW, c.route, l.cfg.normalizeTopK, gProbs)
  let gLogits = zeros(c.route.logits.shape)
  addSoftmaxGrad(gLogits, c.route.probs, gProbs)
  let f = assignmentFractions(c.disp)
  addAuxRouterGrad(gLogits, c.route.probs, f, l.cfg.auxCoef)
  addZLossRouterGrad(gLogits, c.route.probs, c.route.logits, l.cfg.zLossCoef)
  let dxR = backward(l.router, gLogits)
  let xp = gxFlat.basePtr
  let rp = dxR.contiguous.basePtr
  for i in 0..<gxFlat.numel:
    xp[i] = xp[i] + rp[i]
  unflattenTokens(gxFlat, c.inShape)

method forwardCtx*(l: MoeFfnLayer; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardMoeCtx(l, x)

method backwardCtx*(l: MoeFfnLayer; ctx: LayerCtx; gy: Tensor): Tensor =
  backwardMoeCtx(l, ctx, gy)

method forward*(l: MoeFfnLayer; x: Tensor): Tensor =
  let pair = forwardMoeCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: MoeFfnLayer; gy: Tensor): Tensor =
  backwardMoeCtx(l, takeRunCtx(l), gy)
