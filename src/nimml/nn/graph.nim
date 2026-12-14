## Functional model graph (DAG): builder, validation, topo forward/backward.
## Sequential stays the default Model path; attach a CompiledGraph for free composition.
## G1: input / layer / output only (merge ops in a later lot).
import std/[tables, strutils]
import ../core/tensor
import ../ops/elementwise
import ./layer

type
  PortRef* = object
    ## Reference to a producer node's named output port.
    node*: int
    port*: string

  NodeKind* = enum
    nkInput
    nkLayer
    nkOutput

  GraphNode* = object
    id*: int
    kind*: NodeKind
    name*: string
    layer*: Layer ## nkLayer only; shared by object identity across nodes
    preds*: seq[PortRef]
    outPort*: string
    shapeHint*: seq[int] ## optional rank/shape hint (inputs)

  GraphRun* = ref object
    ## Per-execution caches (LayerCtx) and intermediate values — never on layers.
    values*: seq[Tensor] ## output tensor per node id
    ctxs*: seq[LayerCtx] ## LayerCtx per nkLayer node; nil elsewhere

  CompiledGraph* = ref object of RootObj
    nodes*: seq[GraphNode]
    order*: seq[int] ## topological forward order
    inputs*: seq[int]
    outputs*: seq[int]
    uniqueLayers*: seq[Layer]
    lastRun*: GraphRun ## filled by manual forward for backward

  GraphBuilder* = ref object
    name*: string
    nodes: seq[GraphNode]
    nameToId: Table[string, int]
    sealed: bool

proc port*(node: int; port = "out"): PortRef {.inline.} =
  PortRef(node: node, port: port)

proc graphError(msg: string) {.noinline, noreturn.} =
  raise newException(ValueError, "model graph: " & msg)

proc graph*(name = "Graph"): GraphBuilder =
  GraphBuilder(name: name, nodes: @[], nameToId: initTable[string, int](),
               sealed: false)

proc ensureOpen(g: GraphBuilder) =
  if g.sealed:
    graphError("builder '" & g.name & "' is sealed (already built)")

proc registerName(g: GraphBuilder; name: string; id: int) =
  if name.len == 0:
    graphError("node id " & $id & ": empty name")
  if g.nameToId.hasKey(name):
    graphError("duplicate node name '" & name & "'")
  g.nameToId[name] = id

proc addNode(g: GraphBuilder; kind: NodeKind; name: string;
             layer: Layer; preds: seq[PortRef];
             shapeHint: seq[int] = @[]): PortRef =
  ensureOpen(g)
  let id = g.nodes.len
  registerName(g, name, id)
  g.nodes.add(GraphNode(
    id: id, kind: kind, name: name, layer: layer, preds: preds,
    outPort: "out", shapeHint: shapeHint))
  port(id, "out")

proc input*(g: GraphBuilder; name = "input";
            shape: openArray[int] = []): PortRef =
  ## Declare a graph input. Optional `shape` is a hint checked on forward.
  addNode(g, nkInput, name, nil, @[], @shape)

proc node*(g: GraphBuilder; layer: Layer; input: PortRef;
           name = ""): PortRef =
  ## Attach a mono-input layer. Reusing the same `layer` instance shares weights.
  if layer == nil:
    graphError("node '" & name & "': layer is nil")
  var n = name
  if n.len == 0:
    if layer.name.len > 0: n = layer.name & "_" & $g.nodes.len
    else: n = "node_" & $g.nodes.len
  addNode(g, nkLayer, n, layer, @[input])

proc output*(g: GraphBuilder; x: PortRef; name = "output"): PortRef =
  ## Declare a named output (G1: one primary output for Model.forward).
  addNode(g, nkOutput, name, nil, @[x])

proc resolvePort(g: GraphBuilder; p: PortRef; ctx: string) =
  if p.node < 0 or p.node >= g.nodes.len:
    graphError(ctx & ": invalid port node id " & $p.node)
  let prod = g.nodes[p.node]
  if p.port != prod.outPort:
    graphError(ctx & ": missing port '" & p.port & "' on node '" &
               prod.name & "' (have '" & prod.outPort & "')")

proc topoSort(nodes: seq[GraphNode]): seq[int] =
  let n = nodes.len
  var indeg = newSeq[int](n)
  var adj = newSeq[seq[int]](n)
  for node in nodes:
    var seenPred = initTable[int, bool]()
    for p in node.preds:
      if seenPred.hasKey(p.node): continue
      seenPred[p.node] = true
      adj[p.node].add(node.id)
      inc indeg[node.id]
  var q: seq[int]
  for i in 0..<n:
    if indeg[i] == 0: q.add(i)
  result = newSeqOfCap[int](n)
  var qi = 0
  while qi < q.len:
    let u = q[qi]
    inc qi
    result.add(u)
    for v in adj[u]:
      dec indeg[v]
      if indeg[v] == 0: q.add(v)
  if result.len != n:
    # Find a node still in the residual for a clearer message.
    var involved: seq[string]
    for i in 0..<n:
      if indeg[i] > 0: involved.add(nodes[i].name)
    graphError("cycle involving node(s): " & involved.join(", "))

proc collectUniqueLayers(nodes: seq[GraphNode]): seq[Layer] =
  for node in nodes:
    if node.kind != nkLayer or node.layer == nil: continue
    var found = false
    for u in result:
      if u == node.layer:
        found = true
        break
    if not found:
      result.add(node.layer)

proc validateAndCompile(g: GraphBuilder): CompiledGraph =
  ensureOpen(g)
  if g.nodes.len == 0:
    graphError("builder '" & g.name & "' has no nodes")

  var inputs: seq[int]
  var outputs: seq[int]
  for node in g.nodes:
    case node.kind
    of nkInput:
      if node.preds.len != 0:
        graphError("input '" & node.name & "' must not have predecessors")
      inputs.add(node.id)
    of nkLayer:
      if node.layer == nil:
        graphError("node '" & node.name & "': layer is nil")
      if node.preds.len != 1:
        graphError("node '" & node.name & "': expected 1 input, got " &
                   $node.preds.len)
      resolvePort(g, node.preds[0], "node '" & node.name & "'")
    of nkOutput:
      if node.preds.len != 1:
        graphError("output '" & node.name & "': expected 1 source, got " &
                   $node.preds.len)
      resolvePort(g, node.preds[0], "output '" & node.name & "'")
      outputs.add(node.id)

  if inputs.len == 0:
    graphError("no inputs declared")
  if outputs.len == 0:
    graphError("no outputs declared")

  let order = topoSort(g.nodes)

  # Reachability: every node must be reachable from some input and reach some output.
  var fromInput = newSeq[bool](g.nodes.len)
  var stack = inputs
  for i in inputs: fromInput[i] = true
  var si = 0
  var children = newSeq[seq[int]](g.nodes.len)
  for node in g.nodes:
    for p in node.preds:
      children[p.node].add(node.id)
  while si < stack.len:
    let u = stack[si]
    inc si
    for v in children[u]:
      if not fromInput[v]:
        fromInput[v] = true
        stack.add(v)
  for node in g.nodes:
    if not fromInput[node.id]:
      graphError("node '" & node.name & "' is unreachable from inputs")

  var reachesOut = newSeq[bool](g.nodes.len)
  var parents = newSeq[seq[int]](g.nodes.len)
  for node in g.nodes:
    for p in node.preds:
      parents[node.id].add(p.node)
  stack = outputs
  for i in outputs: reachesOut[i] = true
  si = 0
  while si < stack.len:
    let u = stack[si]
    inc si
    for p in parents[u]:
      if not reachesOut[p]:
        reachesOut[p] = true
        stack.add(p)
  for node in g.nodes:
    if not reachesOut[node.id]:
      graphError("node '" & node.name & "' does not feed any output")

  result = CompiledGraph(
    nodes: g.nodes,
    order: order,
    inputs: inputs,
    outputs: outputs,
    uniqueLayers: collectUniqueLayers(g.nodes),
    lastRun: nil)
  g.sealed = true

proc compile*(g: GraphBuilder): CompiledGraph =
  ## Validate and seal the builder; returns the compiled DAG.
  validateAndCompile(g)

proc primaryInputName*(g: CompiledGraph): string =
  if g.inputs.len != 1:
    graphError("expected exactly 1 input for mono forward, have " &
               $g.inputs.len)
  g.nodes[g.inputs[0]].name

proc primaryOutputName*(g: CompiledGraph): string =
  if g.outputs.len != 1:
    graphError("expected exactly 1 output for mono forward, have " &
               $g.outputs.len)
  g.nodes[g.outputs[0]].name

proc readPred(run: GraphRun; nodes: seq[GraphNode]; p: PortRef): Tensor =
  let t = run.values[p.node]
  if t == nil:
    graphError("internal: missing value for '" & nodes[p.node].name & "'")
  if p.port != nodes[p.node].outPort:
    graphError("internal: bad port '" & p.port & "' on '" &
               nodes[p.node].name & "'")
  t

proc forward*(g: CompiledGraph; x: Tensor; useAutograd: bool): Tensor =
  ## Mono-I/O forward (exactly one input and one output).
  if g.inputs.len != 1 or g.outputs.len != 1:
    graphError("mono forward requires 1 input and 1 output (got " &
               $g.inputs.len & " / " & $g.outputs.len & ")")
  let inNode = g.nodes[g.inputs[0]]
  if inNode.shapeHint.len > 0 and x.shape != inNode.shapeHint:
    graphError("input '" & inNode.name & "': shape " & $x.shape &
               " != hint " & $inNode.shapeHint)

  let run = GraphRun(
    values: newSeq[Tensor](g.nodes.len),
    ctxs: newSeq[LayerCtx](g.nodes.len))
  run.values[inNode.id] = x

  for id in g.order:
    let node = g.nodes[id]
    case node.kind
    of nkInput:
      discard
    of nkLayer:
      let xin = readPred(run, g.nodes, node.preds[0])
      if useAutograd and node.layer.autogradBound:
        run.values[id] = applyLayer(node.layer, xin)
        run.ctxs[id] = nil ## owned by Autograd closure
      else:
        let pair = forwardCtx(node.layer, xin)
        run.values[id] = pair.y
        run.ctxs[id] = pair.ctx
    of nkOutput:
      run.values[id] = readPred(run, g.nodes, node.preds[0])

  g.lastRun = run
  result = run.values[g.outputs[0]]

proc backward*(g: CompiledGraph; gy: Tensor): Tensor =
  ## Manual topo backward. Requires a prior manual forward (`lastRun`).
  if g.lastRun.isNil:
    graphError("backward without forward")
  if g.outputs.len != 1 or g.inputs.len != 1:
    graphError("mono backward requires 1 input and 1 output")
  let run = g.lastRun
  var grads = newSeq[Tensor](g.nodes.len)
  grads[g.outputs[0]] = gy

  for ii in countdown(g.order.len - 1, 0):
    let id = g.order[ii]
    let node = g.nodes[id]
    let gout = grads[id]
    if gout == nil: continue
    case node.kind
    of nkOutput:
      let p = node.preds[0]
      if grads[p.node] == nil:
        grads[p.node] = gout
      else:
        # Fan-in accumulation (future multi-consumer); G1 chains are single-use.
        var acc = empty(gout.shape)
        addInto(acc, grads[p.node], gout)
        grads[p.node] = acc
    of nkLayer:
      if node.layer.autogradBound:
        graphError("layer '" & node.name &
                   "' is autograd-bound; use applyLayer and Tensor.backward")
      let ctx = run.ctxs[id]
      if ctx == nil:
        graphError("node '" & node.name & "': missing LayerCtx for backward")
      let dx = backwardCtx(node.layer, ctx, gout)
      let p = node.preds[0]
      if grads[p.node] == nil:
        grads[p.node] = dx
      else:
        var acc = empty(dx.shape)
        addInto(acc, grads[p.node], dx)
        grads[p.node] = acc
    of nkInput:
      discard

  result = grads[g.inputs[0]]
  if result == nil:
    graphError("internal: no gradient reached input")
  g.lastRun = nil

proc `$`*(g: CompiledGraph): string =
  "CompiledGraph(nodes=" & $g.nodes.len & ", layers=" &
    $g.uniqueLayers.len & ", inputs=" & $g.inputs.len &
    ", outputs=" & $g.outputs.len & ")"
