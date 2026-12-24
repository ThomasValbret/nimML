## Sequential container + optional functional graph + parameter aggregation.
## Autograd bridge: bindAutograd + forward (applyLayer) + Tensor.backward.
## `setup` is filled by `train/configure.configure` (typed as RootRef to avoid nn→train cycle).
## `graph != nil` ⇒ topo execution via `nn/graph` (mono or named multi I/O).
import std/[strutils, tables]
import ../core/[tensor, autograd]
import ../ops/nn_layers
import ./parameter
import ./layers/linear
import ./graph
import ./activation_checkpoint
export graph, activation_checkpoint

type
  Model* = ref object
    layers*: seq[Layer] ## Sequential order, or unique layers when `graph` is set
    name*: string
    setup*: RootRef ## ModelSetup from train/configure when configured
    graph*: CompiledGraph ## nil ⇒ Sequential legacy path
    checkpointEnabled: bool
    checkpointSpan, checkpointBudget: int
    checkpointRun: ActivationCheckpointRun

# ------------------------------------------------- construction
proc sequential*(layers: varargs[Layer]): Model =
  Model(layers: @layers, name: "Sequential", graph: nil)

proc sequential*(name: string): Model = Model(layers: @[], name: name, graph: nil)

proc add*(m: Model, l: Layer) =
  if m.graph != nil:
    raise newException(ValueError,
      "cannot add layers to a graph model; rebuild the graph instead")
  m.layers.add(l)

proc build*(g: GraphBuilder): Model =
  ## Validate, seal, and wrap a functional graph as a Model (mono I/O ready).
  let cg = compile(g)
  Model(layers: cg.uniqueLayers, name: g.name, graph: cg)

proc isSequential*(m: Model): bool {.inline.} = m.graph.isNil

proc graphLayerStablePath*(m: Model; layer: Layer): string =
  ## Checkpoint layerPath for a unique layer in a graph (ACK #50).
  ## Unique `Layer.name` → that name; else `nodes.<firstNodeId>`.
  if m.graph.isNil:
    raise newException(ValueError, "graphLayerStablePath requires a graph model")
  if layer == nil:
    raise newException(ValueError, "graphLayerStablePath: nil layer")
  var firstNode = ""
  for id in m.graph.order:
    let n = m.graph.nodes[id]
    if n.kind == nkLayer and n.layer == layer:
      firstNode = n.name
      break
  if firstNode.len == 0:
    raise newException(ValueError, "layer not found in graph")
  if layer.name.len > 0:
    var count = 0
    for u in m.graph.uniqueLayers:
      if u.name == layer.name: inc count
    if count == 1: return layer.name
  "nodes." & firstNode

proc assignGraphStableKeys*(m: Model) =
  ## Align each unique layer's `name` with its stable layerPath so that
  ## Parameter.assignModelStableKeys (#40) can use unique names as paths.
  ## No-op for Sequential models.
  if m.graph.isNil: return
  for layer in m.graph.uniqueLayers:
    layer.name = graphLayerStablePath(m, layer)

proc `$`*(m: Model): string =
  if m.graph != nil:
    "Model(" & m.name & ", graph, " & $m.layers.len & " layers)"
  else:
    "Model(" & m.name & ", " & $m.layers.len & " layers)"

# ------------------------------------------------- modes
proc train*(m: Model) =
  for l in m.layers: l.training = true

proc eval*(m: Model) =
  for l in m.layers: l.training = false

proc isTraining*(m: Model): bool =
  for l in m.layers:
    if not l.training: return false
  true

proc bindAutograd*(m: Model) =
  for l in m.layers: bindAutograd(l)

proc unbindAutograd*(m: Model) =
  for l in m.layers: unbindAutograd(l)

proc hasAutogradBound*(m: Model): bool =
  for l in m.layers:
    if l.autogradBound: return true
  false

proc assertUniformDiffMode*(m: Model) =
  ## Raises if some layers are autograd-bound and others with params are not.
  var seenBound = false
  var seenManual = false
  for l in m.layers:
    if l.params.len == 0: continue
    if l.autogradBound: seenBound = true
    else: seenManual = true
  if seenBound and seenManual:
    raise newException(ValueError,
      "mixed differentiation modes on model layers; bind or unbind all")

proc activationCheckpointingEnabled*(m: Model): bool = m.checkpointEnabled

proc enableActivationCheckpointing*(m: Model; segmentLayers=0; maxBoundaryBytes=0) =
  ## Runtime-only policy. Replan each training forward (including smaller batches).
  if m == nil or not m.isSequential or segmentLayers < 0 or maxBoundaryBytes < 0:
    raise newException(ValueError,"invalid sequential activation checkpoint policy")
  validateCheckpointLayers(m.layers)
  discardCheckpointRun(m.checkpointRun)
  m.checkpointRun = nil
  # Remove stale regular-manual caches when switching policy.
  for l in m.layers:
    discard takeRunCtx(l)
    l.cacheY = nil
  m.checkpointSpan = segmentLayers
  m.checkpointBudget = maxBoundaryBytes
  m.checkpointEnabled = true

proc disableActivationCheckpointing*(m: Model) =
  discardCheckpointRun(m.checkpointRun)
  m.checkpointRun = nil
  if m.checkpointEnabled:
    for l in m.layers:
      if l != nil:
        discard takeRunCtx(l)
        l.cacheY = nil
  m.checkpointEnabled = false

proc activationMemoryPlan*(m: Model; inputShape: openArray[int]): ActivationCheckpointPlan =
  if m == nil or not m.isSequential:
    raise newException(ValueError,"activation memory planning requires Sequential")
  planActivationMemory(m.layers,inputShape,m.checkpointSpan,m.checkpointBudget)

proc retainedCheckpointBytes*(m: Model): int =
  ## Manual pending forward only. Autograd runs are owned by their returned tensor.
  savedActivationBytes(m.checkpointRun)

# ------------------------------------------------- forward / backward
proc forward*(m: Model, x: Tensor): Tensor =
  if m.graph != nil:
    return forward(m.graph, x, useAutograd = m.hasAutogradBound)
  if m.checkpointEnabled:
    discardCheckpointRun(m.checkpointRun)
    m.checkpointRun = nil
    if isGradEnabled() and not m.isTraining:
      for l in m.layers:
        if l.training:
          raise newException(ValueError,"activation checkpoint requires uniform training mode")
    if m.isTraining and isGradEnabled():
      validateCheckpointLayers(m.layers)
      for l in m.layers:
        # Inference using the ordinary path may have left non-checkpoint caches.
        discard takeRunCtx(l)
        l.cacheY = nil
      assertUniformDiffMode(m)
      if m.hasAutogradBound:
        return checkpointAutogradForward(m.layers,x,m.checkpointSpan,m.checkpointBudget)
      let pair = checkpointManualForward(m.layers,x,m.checkpointSpan,m.checkpointBudget)
      m.checkpointRun = pair.run
      return pair.y
  result = x
  for l in m.layers:
    if l.autogradBound:
      result = applyLayer(l, result)
    else:
      result = forward(l, result)

proc forward*(m: Model, inputs: Table[string, Tensor]): Table[string, Tensor] =
  ## Named multi-input / multi-output forward (graph models only).
  if m.graph.isNil:
    raise newException(ValueError,
      "named forward requires a graph model; use forward(model, x) for Sequential")
  forward(m.graph, inputs, useAutograd = m.hasAutogradBound)

proc backward*(m: Model, gy: Tensor): Tensor =
  ## Manual model backward. Raises if any layer is autograd-bound.
  if m.graph != nil:
    return backward(m.graph, gy)
  if m.checkpointEnabled:
    let run = m.checkpointRun
    m.checkpointRun = nil
    if not matchesCheckpointLayers(run,m.layers) or m.hasAutogradBound:
      discardCheckpointRun(run)
      raise newException(ValueError,"missing or incompatible manual checkpoint forward")
    return checkpointBackward(run,gy)
  result = gy
  for i in countdown(m.layers.len - 1, 0):
    result = manualBackward(m.layers[i], result)

proc backward*(m: Model, gys: Table[string, Tensor]): Table[string, Tensor] =
  ## Named multi-output manual backward (graph models only).
  if m.graph.isNil:
    raise newException(ValueError,
      "named backward requires a graph model")
  backward(m.graph, gys)

# ------------------------------------------------- paramètres
proc params*(m: Model): seq[Tensor] =
  for l in m.layers:
    for p in l.params:
      result.add(p)

proc grads*(m: Model): seq[Tensor] =
  for l in m.layers:
    for g in l.grads:
      result.add(g)

proc parameters*(m: Model): seq[Parameter] =
  ## Flat Parameter list in layer order (may contain duplicates if tied later).
  for l in m.layers:
    for p in l.parameters:
      result.add(p)

proc uniqueParameters*(m: Model): seq[Parameter] =
  ## Deduplicate by runtime identity, not a possibly identical architecture name.
  collectUniqueParameters(m.parameters)

type TrainingSlots* = object
  ## Full physical slot numbering, with nil masks for aliases and frozen weights.
  values*, grads*: seq[Tensor]
  physical*: seq[Tensor]
  ownerIndices*: seq[int]
  canonical*: seq[Parameter]

proc trainingSlots*(m: Model): TrainingSlots =
  ## First owner wins, without compacting indices used by legacy checkpoints.
  ## Explicit ties must share both weight and gradient; ambiguous views or
  ## distinct Parameter wrappers over the same weight fail rather than corrupting state.
  var ids=initTable[ParameterId,Parameter]()
  var seen=initTable[pointer,int]()
  var first:seq[int]
  var allGrads:seq[Tensor]
  for l in m.layers:
    if l==nil or l.params.len!=l.grads.len or
        (l.parameters.len!=0 and l.parameters.len!=l.params.len):
      raise newException(ValueError,"inconsistent layer parameter slots")
    for j,w in l.params:
      let g=l.grads[j]
      let param=if l.parameters.len==0: nil else: l.parameters[j]
      let slot=result.physical.len
      result.physical.add(w)
      allGrads.add(g)
      result.canonical.add(param)
      result.ownerIndices.add(slot)
      result.values.add(nil)
      result.grads.add(nil)
      if l.parameters.len!=0:
        if param==nil or uint64(param.id)==0 or param.value!=w or param.grad!=g or w==nil or g==nil:
          raise newException(ValueError,"canonical parameter aliases are inconsistent")
        if ids.hasKey(param.id) and ids[param.id]!=param:
          raise newException(ValueError,"duplicate ParameterId")
        ids[param.id]=param
      if w==nil:
        if g!=nil: raise newException(ValueError,"gradient without weight")
        continue
      if g!=nil and (w.shape!=g.shape or not w.isContiguous or not g.isContiguous or sameBuffer(w,g)):
        raise newException(ValueError,"invalid training weight/gradient")
      let key=cast[pointer](w)
      if seen.hasKey(key):
        let owner=seen[key]
        if allGrads[owner]!=g or result.canonical[owner]!=param:
          raise newException(ValueError,"shared weight needs one canonical gradient and owner")
        result.ownerIndices[slot]=owner
        continue
      for owner in first:
        if sameBuffer(w,result.physical[owner]) or sameBuffer(w,allGrads[owner]) or
            sameBuffer(g,result.physical[owner]) or sameBuffer(g,allGrads[owner]):
          raise newException(ValueError,"ambiguous aliased training storage")
      seen[key]=slot
      first.add(slot)
      if g!=nil and (param==nil or param.trainable):
        result.values[slot]=w
        result.grads[slot]=g

proc layerStablePath*(m: Model, layerIndex: int): string =
  ## Sequential path segment for checkpoints: prefer unique `name`, else index.
  doAssert layerIndex >= 0 and layerIndex < m.layers.len
  let l = m.layers[layerIndex]
  if m.graph != nil: return graphLayerStablePath(m, l)
  if l.name.len > 0 and not l.name.contains(' '):
    var count = 0
    for x in m.layers:
      if x.name == l.name: inc count
    if count == 1: return l.name
  "layers." & $layerIndex

proc assignModelStableKeys*(m: Model) =
  ## A shared parameter takes its first canonical owner path.
  discard m.uniqueParameters # fail on conflicting process IDs before assigning keys
  var seen = initTable[ParameterId, bool]()
  var keys = initTable[string, bool]()
  for li, l in m.layers:
    if not hasCanonicalParameters(l): continue
    let base = layerStablePath(m, li)
    for pi, p in l.parameters:
      if p == nil or seen.hasKey(p.id): continue
      let slot = if l of DenseLayer and pi == 0: "W"
                 elif l of DenseLayer and pi == 1: "b"
                 else: "p" & $pi
      let key = paramStableKey(base, slot)
      if keys.hasKey(key):
        raise newException(ValueError, "duplicate parameter key: " & key)
      setStableKey(p, key)
      seen[p.id] = true
      keys[key] = true

proc parameterRegistry*(m: Model): ParameterRegistry =
  ## Registry snapshot explicitly owned by its caller, scoped to this model.
  assignModelStableKeys(m)
  result = newParameterRegistry()
  for p in m.uniqueParameters: discard register(result, p)

proc numParams*(m: Model): int =
  for l in m.layers:
    for p in l.params:
      result += p.numel

proc numParams*(l: Layer): int =
  for p in l.params: result += p.numel

proc zeroModelGrads*(m: Model) =
  for l in m.layers:
    zeroLayerGrads(l)

# ------------------------------------------------- résumé
proc summary*(m: Model) =
  let kind = if m.graph != nil: "graph" else: "sequential"
  echo "Model: ", m.name, "  [", kind, "] (", m.layers.len, " layers, ",
       m.numParams, " params)"
  echo "-".repeat(60)
  for i, l in m.layers:
    echo "  [", i, "] ", alignLeft(l.name, 16),
         " params=", numParams(l)
  echo "-".repeat(60)
  echo "Total params: ", m.numParams
