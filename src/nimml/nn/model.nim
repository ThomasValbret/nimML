## Sequential container + optional functional graph + parameter aggregation.
## Autograd bridge: bindAutograd + forward (applyLayer) + Tensor.backward.
## `setup` is filled by `train/configure.configure` (typed as RootRef to avoid nn→train cycle).
## `graph != nil` ⇒ topo execution via `nn/graph` (mono or named multi I/O).
import std/[strutils, tables]
import ../core/tensor
import ../ops/nn_layers
import ./parameter
import ./layers/linear
import ./graph
export graph

type
  Model* = ref object
    layers*: seq[Layer] ## Sequential order, or unique layers when `graph` is set
    name*: string
    setup*: RootRef ## ModelSetup from train/configure when configured
    graph*: CompiledGraph ## nil ⇒ Sequential legacy path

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

# ------------------------------------------------- forward / backward
proc forward*(m: Model, x: Tensor): Tensor =
  if m.graph != nil:
    return forward(m.graph, x, useAutograd = m.hasAutogradBound)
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
