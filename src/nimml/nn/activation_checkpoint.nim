## Sequential activation checkpointing. Store segment boundaries, not interior
## LayerCtx objects; recompute one segment at a time in reverse order.
## Strict replay subset: Dense (including mixed), Activation, Flatten.
import ../core/[alloc, tensor, autograd]
import ../runtime/execution_context
import ./layer
import ./layers/[linear, activation, flatten]

type
  ActivationCheckpointPlan* = object
    segmentStarts*: seq[int]    ## zero-based inclusive layer indices
    segmentLayers*: int          ## fixed span, final segment can be shorter
    inputShape*, outputShape*: seq[int]
    boundaryBytes*: int          ## retained FP32 segment input payload
    replayBytes*: int            ## largest segment logical input/output payload
    modeledPeakBytes*: int        ## boundaryBytes + replayBytes (not RSS)
    fullActivationBytes*: int    ## logical input + all layer outputs

  LayerStamp = object
    layer: Layer
    weights, gradients: seq[Tensor]
    owners: seq[Parameter]
    digest: uint64

  ActivationCheckpointRun* = ref object
    plan: ActivationCheckpointPlan
    layers: seq[Layer]
    boundaries: seq[Tensor]
    stamps: seq[LayerStamp]
    context: ExecutionContext
    threads: int
    deterministic: bool
    isa: string
    trace, consumed: bool

proc require(ok: bool; msg: string) =
  if not ok: raise newException(ValueError, "activation checkpoint: " & msg)

proc checkedAdd(a,b: int): int =
  require(a >= 0 and b >= 0 and a <= high(int)-b,"size overflow")
  a+b

proc payload(shape: openArray[int]): int =
  require(shape.len > 0, "positive-rank input required")
  for d in shape: require(d > 0,"positive dimensions required")
  let n = numel(shape)
  require(n <= high(int) div sizeof(float32),"payload overflow")
  n*sizeof(float32)

proc validateReplayLayer(l: Layer) =
  require(l != nil,"nil layer")
  if l of DenseLayer:
    let d = DenseLayer(l)
    require(d.pW != nil and d.pB != nil and d.params.len == 2 and
            d.grads.len == 2 and d.parameters.len == 2,"Dense slots unavailable")
    require(d.W == d.pW.value and d.b == d.pB.value and
            d.parameters[0] == d.pW and d.parameters[1] == d.pB and
            d.params[0] == d.W and d.params[1] == d.b and
            d.grads[0] == d.pW.grad and d.grads[1] == d.pB.grad,
            "inconsistent Dense parameter aliases")
    for i,w in d.params:
      checkTensor(w)
      checkTensor(d.grads[i])
      require(w.isContiguous and d.grads[i].isContiguous and
              w.shape == d.grads[i].shape and not sameBuffer(w,d.grads[i]) and
              w.backwardFn == nil,"invalid Dense weight or gradient")
    require(d.W.shape.len == 2 and d.b.shape == @[d.W.shape[1]],
            "invalid Dense dimensions")
  elif l of ActivationLayer:
    require(l.params.len == 0 and l.grads.len == 0 and l.parameters.len == 0 and
            ActivationLayer(l).actName in ["relu","sigmoid","tanh","gelu","gelu_tanh"],
            "unsupported activation")
  elif l of FlattenLayer:
    require(l.params.len == 0 and l.grads.len == 0 and l.parameters.len == 0,
            "invalid Flatten slots")
  else:
    raise newException(ValueError,"activation checkpoint: unsupported layer '" &
                       l.name & "'; replay requires deterministic audited layers")

proc validateCheckpointLayers*(layers: openArray[Layer]) =
  require(layers.len > 0,"empty sequence")
  for l in layers: validateReplayLayer(l)

proc nextShape(l: Layer; shape: seq[int]): seq[int] =
  if l of DenseLayer:
    let d = DenseLayer(l)
    require(shape.len == 2 and shape[1] == d.W.shape[0],"Dense input shape")
    result = @[shape[0],d.W.shape[1]]
  elif l of FlattenLayer:
    require(shape.len >= 2,"Flatten requires a batch axis")
    result = @[shape[0],numel(shape) div shape[0]]
  else:
    result = shape

proc planActivationMemory*(layers: openArray[Layer]; inputShape: openArray[int];
                           segmentLayers=0; maxBoundaryBytes=0): ActivationCheckpointPlan =
  ## 0 = choose a uniform span minimizing the modeled live activation payload.
  ## Positive maxBoundaryBytes = hard cap on saved boundary payload only.
  ## No allocation of actual tensors during planning.
  require(segmentLayers >= 0 and maxBoundaryBytes >= 0,"negative policy")
  validateCheckpointLayers(layers)
  var shape = @inputShape
  var sizes = @[payload(shape)]
  for l in layers:
    shape = nextShape(l,shape)
    sizes.add(payload(shape))
  var prefix = @[0]
  for size in sizes: prefix.add(checkedAdd(prefix[^1],size))
  let n = layers.len
  let first = if segmentLayers == 0: 1 else: min(segmentLayers,n)
  let last = if segmentLayers == 0: n else: first
  var found = false
  for span in first..last:
    var starts: seq[int]
    var retained = 0
    var replay = 0
    var i = 0
    while i < n:
      starts.add(i)
      retained = checkedAdd(retained,sizes[i])
      let stop = i + min(span,n-i)
      replay = max(replay,prefix[stop+1]-prefix[i])
      i = stop
    if maxBoundaryBytes > 0 and retained > maxBoundaryBytes: continue
    let peak = checkedAdd(retained,replay)
    if not found or peak < result.modeledPeakBytes or
        (peak == result.modeledPeakBytes and retained < result.boundaryBytes):
      result = ActivationCheckpointPlan(segmentStarts: starts,segmentLayers: span,
        inputShape: @inputShape,outputShape: shape,boundaryBytes: retained,
        replayBytes: replay,modeledPeakBytes: peak,fullActivationBytes: prefix[^1])
      found = true
  require(found,"boundary budget cannot be satisfied")

proc mix(h: var uint64; v: uint64) {.inline.} =
  h = (h xor v)*1099511628211'u64

proc stamp(l: Layer): LayerStamp =
  validateReplayLayer(l)
  result.layer = l
  result.weights = @(l.params)
  result.gradients = @(l.grads)
  result.owners = @(l.parameters)
  var h = 14695981039346656037'u64
  mix(h,uint64(ord(l.training)))
  mix(h,uint64(ord(l.autogradBound)))
  if l of DenseLayer:
    mix(h,uint64(ord(DenseLayer(l).densePrecision)))
  elif l of ActivationLayer:
    for c in ActivationLayer(l).actName: mix(h,uint64(ord(c)))
  for i,w in l.params:
    let p = l.parameters[i]
    mix(h,uint64(p.id))
    mix(h,p.version)
    mix(h,uint64(ord(p.trainable)))
    mix(h,uint64(ord(w.requiresGrad)))
    mix(h,uint64(w.shape.len))
    for d in w.shape: mix(h,uint64(d))
    for j in 0..<w.numel: mix(h,uint64(cast[uint32](w.basePtr[j])))
  result.digest = h

proc sameStamp(a,b: LayerStamp): bool =
  a.layer == b.layer and a.weights == b.weights and a.gradients == b.gradients and
    a.owners == b.owners and a.digest == b.digest

proc savedActivationBytes*(run: ActivationCheckpointRun): int =
  if run != nil and not run.consumed: run.plan.boundaryBytes else: 0

proc matchesCheckpointLayers*(run: ActivationCheckpointRun; layers: openArray[Layer]): bool =
  if run == nil or layers.len != run.layers.len: return false
  for i,l in layers:
    if l != run.layers[i]: return false
  true

proc discardCheckpointRun*(run: ActivationCheckpointRun) =
  if run != nil:
    run.consumed = true
    run.boundaries.setLen(0)
    run.stamps.setLen(0)
    run.layers.setLen(0)
    run.context = nil

proc capture(layers: openArray[Layer]; x: Tensor; segmentLayers,maxBoundaryBytes: int;
             trace: bool): tuple[y: Tensor, run: ActivationCheckpointRun] =
  checkTensor(x)
  let plan = planActivationMemory(layers,x.shape,segmentLayers,maxBoundaryBytes)
  let ctx = currentExecutionContext()
  let run = ActivationCheckpointRun(plan: plan,layers: @layers,context: ctx,
    threads: ctx.threads,deterministic: ctx.deterministic,isa: $ctx.isa,trace: trace)
  for l in layers:
    require(l.training and l.autogradBound == trace,"training/Autograd mode mismatch")
    if trace:
      bindAutograd(l) # resynchronize trainability and canonical aliases
    else:
      require(not layerHasTrackedParams(l),"manual replay requires untracked parameters")
    run.stamps.add(stamp(l))
  var y = x
  noGrad:
    for i,start in plan.segmentStarts:
      # Explicit snapshot isolates the boundary from subsequent source mutation.
      let saved = empty(y.shape)
      saved.copyInto(y)
      run.boundaries.add(saved)
      y = saved
      let stop = if i+1 < plan.segmentStarts.len: plan.segmentStarts[i+1] else: layers.len
      for j in start..<stop:
        # Never publish a per-layer run context or retain it outside this call.
        y = forwardCtx(layers[j],y).y
  require(y.shape == plan.outputShape,"planned output shape differs from execution")
  (y,run)

proc checkpointManualForward*(layers: openArray[Layer]; x: Tensor;
                              segmentLayers=0; maxBoundaryBytes=0):
                              tuple[y: Tensor,run: ActivationCheckpointRun] =
  capture(layers,x,segmentLayers,maxBoundaryBytes,false)

proc validateRun(run: ActivationCheckpointRun; gy: Tensor) =
  require(run != nil and not run.consumed,"missing or consumed forward")
  checkTensor(gy)
  require(gy.shape == run.plan.outputShape,"output gradient shape mismatch")
  let ctx = currentExecutionContext()
  require(ctx == run.context and ctx.threads == run.threads and
          ctx.deterministic == run.deterministic and $ctx.isa == run.isa,
          "execution context changed before replay")
  # Validate all weights/modes before committing any segment gradients.
  for i,l in run.layers:
    require(sameStamp(run.stamps[i],stamp(l)),"parameter or layer state changed before replay")

proc replayManual(run: ActivationCheckpointRun; start,stop: int;
                  x,gy: Tensor): Tensor =
  var contexts = newSeq[LayerCtx](stop-start)
  var y = x
  noGrad:
    for i in start..<stop:
      let pair = forwardCtx(run.layers[i],y)
      y = pair.y
      contexts[i-start] = pair.ctx
    result = gy
    for i in countdown(stop-1,start):
      result = backwardCtx(run.layers[i],contexts[i-start],result)
      contexts[i-start] = nil

proc replayAutograd(run: ActivationCheckpointRun; start,stop: int;
                    x,gy: Tensor): Tensor =
  # Fresh leaf, same compact snapshot: no traversal into the original graph.
  let leaf = detach(x)
  leaf.requiresGrad = true
  var y = leaf
  for i in start..<stop: y = applyLayer(run.layers[i],y)
  backward(y,gy)
  result = leaf.grad
  require(result != nil,"missing replay input gradient")

proc checkpointBackward*(run: ActivationCheckpointRun; gy: Tensor): Tensor =
  ## One shot. Release all boundary snapshots even on failure. A failure during
  ## replay (e.g. allocation failure) can leave partial gradients; caller clears.
  try:
    validateRun(run,gy)
    if run.trace: require(isGradEnabled(),"Autograd replay requires grad mode")
    result = gy
    for s in countdown(run.plan.segmentStarts.high,0):
      let start = run.plan.segmentStarts[s]
      let stop = if s+1 < run.plan.segmentStarts.len: run.plan.segmentStarts[s+1] else: run.layers.len
      let boundary = run.boundaries[s]
      run.boundaries[s] = nil
      if run.trace:
        result = replayAutograd(run,start,stop,boundary,result)
      else:
        result = replayManual(run,start,stop,boundary,result)
  finally:
    discardCheckpointRun(run)

proc checkpointAutogradForward*(layers: openArray[Layer]; x: Tensor;
                                segmentLayers=0; maxBoundaryBytes=0): Tensor =
  require(isGradEnabled(),"Autograd checkpoint requires grad mode")
  let pair = capture(layers,x,segmentLayers,maxBoundaryBytes,true)
  let run = pair.run
  result = pair.y
  let parent = x
  let tracked = parent.requiresGrad
  var parents = @[parent]
  for l in layers:
    for p in l.params:
      if p.requiresGrad and p notin parents: parents.add(p)
  # One outer serial node. Inner replay uses existing Layer/Autograd bridge,
  # including canonical shared/frozen parameter accumulation.
  makeOp(result,parents,proc(g: Tensor) {.gcsafe.} =
    {.cast(gcsafe).}:
      if parent.requiresGrad != tracked or parent.shape != run.plan.inputShape:
        discardCheckpointRun(run)
        raise newException(ValueError,"activation checkpoint: input metadata changed")
      let dx = checkpointBackward(run,g)
      if tracked: addGrad(parent,dx))
