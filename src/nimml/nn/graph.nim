## Functional model graph (DAG): builder, validation, topo forward/backward.
## Sequential stays the default Model path; attach a CompiledGraph for free composition.
## G2: input / layer / add / mul / concat / output.
import std/[tables, strutils]
import ../core/[tensor, autograd]
import ../ops/elementwise
import ../parallel/pool
import ../runtime/execution_context
import ./layer

type
  PortRef* = object
    ## Reference to a producer node's named output port.
    node*: int
    port*: string

  NodeKind* = enum
    nkInput
    nkLayer
    nkAdd
    nkMul
    nkConcat
    nkOutput

  GraphNode* = object
    id*: int
    kind*: NodeKind
    name*: string
    layer*: Layer ## nkLayer only; shared by object identity across nodes
    preds*: seq[PortRef]
    outPort*: string
    shapeHint*: seq[int] ## optional exact producer shape constraint
    axis*: int ## nkConcat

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
             shapeHint: seq[int] = @[]; axis = 0): PortRef =
  ensureOpen(g)
  let id = g.nodes.len
  registerName(g, name, id)
  g.nodes.add(GraphNode(
    id: id, kind: kind, name: name, layer: layer, preds: preds,
    outPort: "out", shapeHint: shapeHint, axis: axis))
  port(id, "out")

proc input*(g: GraphBuilder; name = "input";
            shape: openArray[int] = []): PortRef =
  ## Declare a graph input. Optional `shape` is a hint checked on forward.
  for d in shape:
    if d<0: graphError("negative dimension in shape hint")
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

proc add*(g: GraphBuilder; a, b: PortRef; name = ""): PortRef =
  ## Elementwise add with identical input shapes.
  let n = if name.len > 0: name else: "add_" & $g.nodes.len
  addNode(g, nkAdd, n, nil, @[a, b])

proc mul*(g: GraphBuilder; a, b: PortRef; name = ""): PortRef =
  ## Elementwise multiply.
  let n = if name.len > 0: name else: "mul_" & $g.nodes.len
  addNode(g, nkMul, n, nil, @[a, b])

proc concat*(g: GraphBuilder; xs: openArray[PortRef]; axis: int;
             name = ""): PortRef =
  ## Concatenate tensors along `axis` (≥2 inputs).
  if xs.len < 2:
    graphError("concat requires at least 2 inputs")
  if axis < 0:
    graphError("concat axis must be >= 0")
  let n = if name.len > 0: name else: "concat_" & $g.nodes.len
  addNode(g, nkConcat, n, nil, @xs, axis = axis)

proc output*(g: GraphBuilder; x: PortRef; name = "output"): PortRef =
  ## Declare a named output (mono path uses the sole / primary output).
  addNode(g, nkOutput, name, nil, @[x])

proc resolvePort(g: GraphBuilder; p: PortRef; ctx: string) =
  if p.node < 0 or p.node >= g.nodes.len:
    graphError(ctx & ": invalid port node id " & $p.node)
  let prod = g.nodes[p.node]
  if p.port != prod.outPort:
    graphError(ctx & ": missing port '" & p.port & "' on node '" &
               prod.name & "' (have '" & prod.outPort & "')")

proc setGraphShapeHint*(g:GraphBuilder;p:PortRef;shape:openArray[int]) =
  ## Exact shape constraint on a producer. Never silently replace a contract.
  ensureOpen(g)
  resolvePort(g,p,"shape hint")
  if g.nodes[p.node].kind==nkOutput:
    graphError("shape hint must constrain a producer, not an output declaration")
  for d in shape:
    if d<0: graphError("negative dimension in shape hint")
  if shape.len==0: return
  let old=g.nodes[p.node].shapeHint
  if old.len>0 and old!= @shape: graphError("conflicting shape hints")
  g.nodes[p.node].shapeHint= @shape

proc inlineGraph*(g:GraphBuilder;fragment:CompiledGraph;
                  bindings:Table[string,PortRef];prefix:string):Table[string,PortRef] =
  ## Flatten a compiled fragment into a parent DAG, sharing Layer objects
  ## deliberately. Prefix internal node names; return named fragment outputs.
  ## Stage every change so a failed binding leaves the parent builder intact.
  if g==nil or fragment==nil or prefix.len==0:
    graphError("invalid graph fragment or namespace")
  ensureOpen(g)
  if bindings.len!=fragment.inputs.len:
    graphError("fragment input binding count mismatch")
  let staged=graph(g.name)
  for n in g.nodes:
    staged.nodes.add(n)
    staged.nameToId[n.name]=n.id
  var mapped=initTable[int,PortRef]()
  for id in fragment.inputs:
    let n=fragment.nodes[id]
    if not bindings.hasKey(n.name):
      graphError("missing fragment input '" & n.name & "'")
    let bound=bindings[n.name]
    resolvePort(g,bound,"fragment input")
    if g.nodes[bound.node].kind==nkOutput:
      graphError("cannot bind fragment to an output declaration")
    setGraphShapeHint(staged,bound,n.shapeHint)
    mapped[id]=bound
  result=initTable[string,PortRef]()
  for id in fragment.order:
    let n=fragment.nodes[id]
    if n.kind==nkInput: continue
    var preds:seq[PortRef]
    for pred in n.preds:
      if not mapped.hasKey(pred.node) or pred.port!=fragment.nodes[pred.node].outPort:
        graphError("invalid fragment dependency")
      preds.add(mapped[pred.node])
    let name=prefix & "." & n.name
    var inserted:PortRef
    case n.kind
    of nkInput: discard
    of nkOutput:
      if preds.len!=1: graphError("invalid fragment output")
      inserted=preds[0]
      result[n.name]=inserted
    of nkLayer:
      if n.layer==nil or preds.len!=1: graphError("invalid fragment layer")
      # Only explicitly safe context-owning layers may be used repeatedly.
      # Legacy single-cache layers need distinct instances.
      for old in staged.nodes:
        if old.kind==nkLayer and old.layer==n.layer and not n.layer.parallelGraphSafe():
          graphError("reused fragment layer lacks reentrant graph contract: " & n.name)
      inserted=staged.node(n.layer,preds[0],name)
    of nkAdd:
      if preds.len!=2: graphError("invalid fragment add")
      inserted=staged.add(preds[0],preds[1],name)
    of nkMul:
      if preds.len!=2: graphError("invalid fragment mul")
      inserted=staged.mul(preds[0],preds[1],name)
    of nkConcat: inserted=staged.concat(preds,n.axis,name)
    setGraphShapeHint(staged,inserted,n.shapeHint)
    mapped[id]=inserted
  if result.len!=fragment.outputs.len: graphError("invalid fragment outputs")
  g.nodes=move(staged.nodes)
  g.nameToId=move(staged.nameToId)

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
    of nkAdd, nkMul:
      if node.preds.len != 2:
        graphError("node '" & node.name & "': expected 2 inputs, got " &
                   $node.preds.len)
      for i, p in node.preds:
        resolvePort(g, p, "node '" & node.name & "' input " & $i)
    of nkConcat:
      if node.preds.len < 2:
        graphError("concat '" & node.name & "': need ≥2 inputs")
      if node.axis < 0:
        graphError("concat '" & node.name & "': invalid axis")
      for i, p in node.preds:
        resolvePort(g, p, "concat '" & node.name & "' input " & $i)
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

proc accumGrad(grads: var seq[Tensor]; nodeId: int; g: Tensor) =
  if g == nil: return
  if grads[nodeId] == nil:
    grads[nodeId] = g
  else:
    var acc = empty(g.shape)
    addInto(acc, grads[nodeId], g)
    grads[nodeId] = acc

proc concatTensors(xs: seq[Tensor]; axis: int; nodeName: string): Tensor =
  if xs.len == 0:
    graphError("concat '" & nodeName & "': empty")
  let rank = xs[0].shape.len
  if axis >= rank:
    graphError("concat '" & nodeName & "': axis " & $axis &
               " out of rank " & $rank)
  var outShape = xs[0].shape
  var axisLen = 0
  for i, t in xs:
    if t.shape.len != rank:
      graphError("concat '" & nodeName & "': rank mismatch at input " & $i)
    for d in 0..<rank:
      if d == axis: continue
      if t.shape[d] != xs[0].shape[d]:
        graphError("concat '" & nodeName &
                   "': shape mismatch on non-concat dim " & $d)
    if t.shape[axis]>high(int)-axisLen: graphError("concat axis overflow")
    axisLen += t.shape[axis]
  outShape[axis] = axisLen
  result = empty(outShape)
  var offset = 0
  for t in xs:
    let n = t.shape[axis]
    # Public API only (no Tensor.buf) — ready for privatized Tensor fields.
    var view = result.slice(axis, offset, offset + n)
    view.copyInto(t.contiguous)
    offset += n

proc concatForward(xs: seq[Tensor]; axis: int; nodeName: string;
                   useAutograd: bool): Tensor =
  result = concatTensors(xs, axis, nodeName)
  if useAutograd and isGradEnabled():
    var tracked = false
    for t in xs:
      if isTracked(t): tracked = true; break
    if tracked:
      let parents = xs
      let ax = axis
      makeParallelOp(result, parents, proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
        var off = 0
        for p in parents:
          let n = p.shape[ax]
          let gSlice = g.slice(ax, off, off + n).contiguous
          if p.requiresGrad:
            emit(p, gSlice)
          off += n)

proc graphSafe(node:GraphNode; trace = false):bool =
  case node.kind
  of nkAdd,nkMul,nkConcat: true
  of nkLayer:
    if trace:
      node.layer.parallelGraphSafe() and node.layer.parallelAutogradSafe() and
        (node.layer.autogradBound or not layerHasTrackedParams(node.layer))
    else:
      node.layer.parallelGraphSafe() and not node.layer.autogradBound and
        not layerHasTrackedParams(node.layer)
  else: false

proc independentNode(g:CompiledGraph; id:int; batch:seq[int]; reverse:bool):bool =
  let node=g.nodes[id]
  for otherId in batch:
    let other=g.nodes[otherId]
    if not reverse:
      for p in node.preds:
        if p.node==otherId: return false
    else:
      for p in other.preds:
        if p.node==id: return false
    if node.kind==nkLayer and other.kind==nkLayer:
      if node.layer==other.layer: return false
      for a in node.layer.params & node.layer.grads:
        for b in other.layer.params & other.layer.grads:
          if sameBuffer(a,b): return false
  true

proc nodeWork(g:CompiledGraph; run:GraphRun; id:int):float64 =
  let node=g.nodes[id]
  if node.preds.len==0: return 0
  let x=run.values[node.preds[0].node]
  if x==nil: return 0
  result=float64(x.numel)
  if node.kind==nkLayer:
    let width=if x.shape.len>0: max(1,x.shape[^1]) else: 1
    for p in node.layer.params:
      if p!=nil: result+=float64(x.numel div width)*float64(p.numel)

proc runForward(g: CompiledGraph; inputs: Table[string, Tensor];
                useAutograd: bool): Table[string, Tensor] =
  ## Execute the DAG; keys are input / output node names.
  # Never backpropagate through a stale successful run after a failed forward.
  g.lastRun=nil
  for id in g.inputs:
    let name = g.nodes[id].name
    if not inputs.hasKey(name):
      graphError("missing input '" & name & "'")
  for k, _ in inputs:
    var known = false
    for id in g.inputs:
      if g.nodes[id].name == k: known = true; break
    if not known:
      graphError("unknown input '" & k & "'")

  let run = GraphRun(
    values: newSeq[Tensor](g.nodes.len),
    ctxs: newSeq[LayerCtx](g.nodes.len))
  for id in g.inputs:
    let node = g.nodes[id]
    let x = inputs[node.name]
    if x==nil: graphError("nil input '" & node.name & "'")
    if node.shapeHint.len > 0 and x.shape != node.shapeHint:
      graphError("input '" & node.name & "': shape " & $x.shape &
                 " != hint " & $node.shapeHint)
    run.values[id] = x

  proc execute(id:int) =
    let node = g.nodes[id]
    case node.kind
    of nkInput:
      discard
    of nkLayer:
      let xin = readPred(run, g.nodes, node.preds[0])
      if useAutograd and node.layer.autogradBound:
        run.values[id] = applyLayer(node.layer, xin)
        run.ctxs[id] = nil
      else:
        let pair = forwardCtx(node.layer, xin)
        run.values[id] = pair.y
        run.ctxs[id] = pair.ctx
    of nkAdd:
      let a = readPred(run, g.nodes, node.preds[0])
      let b = readPred(run, g.nodes, node.preds[1])
      if a.shape != b.shape:
        graphError("add '" & node.name & "': shape mismatch " &
                   $a.shape & " vs " & $b.shape)
      if useAutograd:
        run.values[id] = add(a, b)
      else:
        var y = empty(a.shape)
        addInto(y, a, b)
        run.values[id] = y
    of nkMul:
      let a = readPred(run, g.nodes, node.preds[0])
      let b = readPred(run, g.nodes, node.preds[1])
      if a.shape != b.shape:
        graphError("mul '" & node.name & "': shape mismatch " &
                   $a.shape & " vs " & $b.shape)
      if useAutograd:
        run.values[id] = mul(a, b)
      else:
        var y = empty(a.shape)
        mulInto(y, a, b)
        run.values[id] = y
    of nkConcat:
      var xs = newSeq[Tensor](node.preds.len)
      for i, p in node.preds:
        xs[i] = readPred(run, g.nodes, p)
      run.values[id] = concatForward(xs, node.axis, node.name, useAutograd)
    of nkOutput:
      run.values[id] = readPred(run, g.nodes, node.preds[0])
    if run.values[id]==nil: graphError("nil output at '" & node.name & "'")
    if node.shapeHint.len>0 and run.values[id].shape!=node.shapeHint:
      graphError("producer shape mismatch at '" & node.name & "'")

  var i=0
  let capacity=parallelCapacity()
  let allowParallel=capacity>1 and currentExecutionContext().memoryLimit==0
  while i<g.order.len:
    let first=g.order[i]
    if not allowParallel or not graphSafe(g.nodes[first],useAutograd) or i+1>=g.order.len:
      execute(first)
      inc i
      continue
    var batch= @[first]
    if allowParallel and graphSafe(g.nodes[first],useAutograd):
      while i+batch.len<g.order.len and batch.len<capacity:
        let id=g.order[i+batch.len]
        if not graphSafe(g.nodes[id],useAutograd) or not independentNode(g,id,batch,false): break
        batch.add(id)
    var work=0.0
    if batch.len>1:
      for id in batch: work+=nodeWork(g,run,id)
    if batch.len>1 and work>=65536.0:
      parallelForWork(batch.len,work,proc(lo,hi:int) {.gcsafe.} =
        # Opted-in layers / pure tensor ops have no shared writes.
        {.cast(gcsafe).}:
          for k in lo..<hi: execute(batch[k]))
    else:
      for id in batch: execute(id)
    i+=batch.len

  g.lastRun = run
  result = initTable[string, Tensor]()
  for id in g.outputs:
    result[g.nodes[id].name] = run.values[id]

proc forward*(g: CompiledGraph; inputs: Table[string, Tensor];
              useAutograd: bool): Table[string, Tensor] =
  ## Multi-input / multi-output forward (named ports).
  runForward(g, inputs, useAutograd)

proc forward*(g: CompiledGraph; x: Tensor; useAutograd: bool): Tensor =
  ## Mono-I/O forward (exactly one input and one output).
  if g.inputs.len != 1 or g.outputs.len != 1:
    graphError("mono forward requires 1 input and 1 output (got " &
               $g.inputs.len & " / " & $g.outputs.len &
               "); use forward(graph, inputsTable, …)")
  var tab = initTable[string, Tensor]()
  tab[g.nodes[g.inputs[0]].name] = x
  let outs = runForward(g, tab, useAutograd)
  result = outs[g.nodes[g.outputs[0]].name]

proc runBackward(g: CompiledGraph;
                 gys: Table[string, Tensor]): Table[string, Tensor] =
  ## Manual topo backward from named output grads → named input grads.
  if g.lastRun.isNil:
    graphError("backward without forward")
  let run = g.lastRun
  if gys.len!=g.outputs.len: graphError("output gradient count mismatch")
  for id in g.outputs:
    let name = g.nodes[id].name
    if not gys.hasKey(name):
      graphError("missing output grad '" & name & "'")
    let gy=gys[name]
    if gy==nil or gy.shape!=run.values[id].shape:
      graphError("output gradient shape mismatch at '" & name & "'")
  for node in g.nodes:
    if node.kind==nkLayer and (node.layer.autogradBound or run.ctxs[node.id]==nil):
      graphError("manual backward requires a manual forward at '" & node.name & "'")
  # Consume before mutating gradients. A failed backward cannot reuse caches.
  g.lastRun=nil
  var grads = newSeq[Tensor](g.nodes.len)
  for id in g.outputs:
    grads[id] = gys[g.nodes[id].name]

  type Contribution=tuple[id:int,value:Tensor]
  proc execute(id:int; deferred:bool):seq[Contribution] =
    template emit(target:int; val:Tensor) =
      if deferred: result.add((target,val))
      else: accumGrad(grads,target,val)
    let node = g.nodes[id]
    let gout = grads[id]
    if gout == nil: return
    case node.kind
    of nkOutput:
      emit(node.preds[0].node,gout)
    of nkLayer:
      if node.layer.autogradBound:
        graphError("layer '" & node.name &
                   "' is autograd-bound; use applyLayer and Tensor.backward")
      let ctx = run.ctxs[id]
      if ctx == nil:
        graphError("node '" & node.name & "': missing LayerCtx for backward")
      let dx = backwardCtx(node.layer, ctx, gout)
      emit(node.preds[0].node,dx)
    of nkAdd:
      emit(node.preds[0].node,gout)
      emit(node.preds[1].node,gout)
    of nkMul:
      let a = readPred(run, g.nodes, node.preds[0])
      let b = readPred(run, g.nodes, node.preds[1])
      var ga = empty(gout.shape)
      var gb = empty(gout.shape)
      mulInto(ga, gout, b)
      mulInto(gb, gout, a)
      emit(node.preds[0].node,ga)
      emit(node.preds[1].node,gb)
    of nkConcat:
      var offset = 0
      for p in node.preds:
        let t = readPred(run, g.nodes, p)
        let n = t.shape[node.axis]
        let gSlice = gout.slice(node.axis, offset, offset + n).contiguous
        emit(p.node,gSlice)
        offset += n
    of nkInput:
      discard

  proc safeBackward(id:int):bool =
    let node=g.nodes[id]
    if not graphSafe(node): return false
    if node.kind==nkLayer:
      # Reject externally tied gradient storage, even if tied to activations
      # or incoming gradients rather than another layer parameter.
      for grad in node.layer.grads:
        for v in run.values:
          if sameBuffer(grad,v): return false
        for v in grads:
          if sameBuffer(grad,v): return false
    true

  var i=g.order.len-1
  let capacity=parallelCapacity()
  let allowParallel=capacity>1 and currentExecutionContext().memoryLimit==0
  while i>=0:
    let first=g.order[i]
    if not allowParallel or not safeBackward(first) or i==0:
      discard execute(first,false)
      dec i
      continue
    var batch= @[first]
    if allowParallel and safeBackward(first):
      while i-batch.len>=0 and batch.len<capacity:
        let id=g.order[i-batch.len]
        if not safeBackward(id) or not independentNode(g,id,batch,true): break
        batch.add(id)
    var work=0.0
    if batch.len>1:
      for id in batch: work+=nodeWork(g,run,id)
    if batch.len>1 and work>=65536.0:
      var contributions=newSeq[seq[Contribution]](batch.len)
      parallelForWork(batch.len,work,proc(lo,hi:int) {.gcsafe.} =
        {.cast(gcsafe).}:
          for k in lo..<hi: contributions[k]=execute(batch[k],true))
      # Preserve reverse topo accumulation order at shared predecessors.
      for group in contributions:
        for c in group: accumGrad(grads,c.id,c.value)
    else:
      for id in batch:
        discard execute(id,false)
    i-=batch.len

  result = initTable[string, Tensor]()
  for id in g.inputs:
    let gx = grads[id]
    if gx == nil:
      graphError("internal: no gradient reached input '" &
                 g.nodes[id].name & "'")
    result[g.nodes[id].name] = gx
  g.lastRun = nil

proc backward*(g: CompiledGraph;
               gys: Table[string, Tensor]): Table[string, Tensor] =
  ## Multi-output manual backward.
  runBackward(g, gys)

proc backward*(g: CompiledGraph; gy: Tensor): Tensor =
  ## Mono-I/O manual backward.
  if g.outputs.len != 1 or g.inputs.len != 1:
    graphError("mono backward requires 1 input and 1 output; use named grads")
  var tab = initTable[string, Tensor]()
  tab[g.nodes[g.outputs[0]].name] = gy
  let gins = runBackward(g, tab)
  result = gins[g.nodes[g.inputs[0]].name]

proc `$`*(g: CompiledGraph): string =
  "CompiledGraph(nodes=" & $g.nodes.len & ", layers=" &
    $g.uniqueLayers.len & ", inputs=" & $g.inputs.len &
    ", outputs=" & $g.outputs.len & ")"
