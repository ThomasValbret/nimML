## Autograd define-by-run (PyTorch-like) — graphe dynamique + topo reverse.
import std/[sets, tables]
import ./[tensor, broadcast, alloc]
import ../data/rng
import ../ops/simd
import ../runtime/[thread_state, execution_context]
import ../parallel/pool

# Depth counter: 0 => grad on (default), >0 => noGrad


template noGrad*(body: untyped) =
  ## Désactive temporairement le tracé (inférence / mesure).
  block:
    inc runtimeThreadState.noGradDepth
    try:
      body
    finally:
      dec runtimeThreadState.noGradDepth

proc isGradEnabled*(): bool {.inline.} = runtimeThreadState.noGradDepth == 0

# Alias used throughout plan sources
template gradEnabled*: bool = isGradEnabled()

proc makeOp*(d: Tensor, parents: seq[Tensor],
             bwd: proc(g: Tensor) {.gcsafe, closure.}) =
  attachOp(d, parents, bwd)

proc isTracked*(t: Tensor): bool {.inline.} =
  t != nil and t.requiresGrad

proc addGrad*(t: Tensor, g: Tensor) =
  checkTensor(t)
  checkTensor(g)
  if t.shape != g.shape:
    raise newException(TensorError,"addGrad: incompatible gradient")
  if not t.requiresGrad: return
  if t.grad != nil:
    checkTensor(t.grad)
    if t.grad.requiresGrad or not t.grad.isContiguous or sameBuffer(t,t.grad):
      raise newException(TensorError,"addGrad: unsafe FP32 gradient destination")
  let n = t.numel
  if n == 0: return
  noGrad:
    let gc = if sameBuffer(g,t.grad): g.to(Scalar) else: g.contiguous
    if t.grad == nil:
      t.grad = empty(t.shape)
      t.grad.copyInto(gc)
    else:
      addPS(t.grad.basePtr, t.grad.basePtr, gc.basePtr, n)

proc makeOp*(d: TensorF64, parents: seq[TensorF64],
             bwd: proc(g: TensorF64) {.gcsafe, closure.}) =
  attachOp(d,parents,bwd)

proc isTracked*(t: TensorF64): bool {.inline.} =
  t != nil and t.requiresGrad

proc detach*(t: TensorF64): TensorF64 =
  checkTensor(t)
  unsafeTensorOf(t.unsafeStorage,t.shape,t.strides,t.offset,t.device)

proc addGrad*(t,g: TensorF64) =
  checkTensor(t)
  checkTensor(g)
  if t.shape != g.shape:
    raise newException(TensorError,"addGrad: incompatible FP64 gradient")
  if not t.requiresGrad: return
  if t.grad == nil:
    t.grad = emptyOf[float64](t.shape)
    t.grad.copyInto(g.detach)
  else:
    checkTensor(t.grad)
    if t.grad.requiresGrad or not t.grad.isContiguous or sameBuffer(t,t.grad):
      raise newException(TensorError,"addGrad: unsafe FP64 gradient destination")
    # Avoid overlap with a caller-provided gradient view.
    let src = if sameBuffer(g,t.grad): g.to(float64) else: g
    let dst = t.grad.basePtr
    if src.isContiguous:
      let ps=src.basePtr
      for i in 0..<t.numel: dst[i] += ps[i]
    else:
      var c = newTensorReadCursor(src)
      for i in 0..<t.numel: dst[i] += nextTensorValue(c)

proc zeroGrad*(t: TensorF64) =
  if t != nil: t.grad = nil

proc zeroGrad*(ts: openArray[TensorF64]) =
  for t in ts: zeroGrad(t)

proc parameterOf*[T](shape: openArray[int]): TensorOf[T] =
  when not (T is float32 or T is float64):
    {.error: "parameterOf supports FP32/FP64 only".}
  result = zerosOf[T](shape)
  result.requiresGrad = true

proc castTracked*[T,U](t: TensorOf[T]; output: typedesc[U]): TensorOf[U] =
  ## Floating cast VJP: cast the incoming adjoint explicitly to source dtype,
  ## as in floating casts in training frameworks. Not a derivative of the
  ## discontinuous bit-level rounding map. Raw to() remains untracked.
  when not ((T is float32 or T is float64) and (U is float32 or U is float64)):
    {.error: "castTracked supports FP32/FP64 only".}
  result = t.to(U)
  if isGradEnabled() and t.requiresGrad:
    let p = t
    let rule = proc(g: TensorOf[U]) {.gcsafe.} =
      addGrad(p,g.to(T))
    when T is U:
      attachOp(result,@[p],rule)
    else:
      attachCastOp(result,p,rule)

type
  GradEmitter* = proc(t, g: Tensor) {.gcsafe, closure.}
  PureBackward* = proc(g: Tensor; emit: GradEmitter) {.gcsafe, closure.}

proc makeParallelOp*(d: Tensor; parents: seq[Tensor]; rule: PureBackward;
                     extraReads: seq[Tensor] = @[]; work = 0.0) =
  ## Opt in only for rules with immutable reads (declare every extra tensor
  ## read), no shared mutable state/RNG and writes only through `emit`.
  ## Emit only declared parents; emitted gradients must remain immutable until
  ## the ordered commit.
  ## The serial callback preserves the previous immediate accumulation API.
  var cost = work
  if cost <= 0.0:
    cost = float64(d.numel)
    for p in parents:
      if p != nil: cost += float64(p.numel)
  let estimate = cost
  attachPreparedOp(d, parents,
    proc(g: Tensor) {.gcsafe.} = rule(g, addGrad),
    proc(g: Tensor): BackwardCommit {.gcsafe.} =
      var parts: seq[tuple[target, value: Tensor]]
      rule(g, proc(t, v: Tensor) {.gcsafe.} =
        if t notin parents:
          raise newException(ValueError, "parallel backward: contribution to undeclared parent")
        parts.add((t, v)))
      result = proc() {.gcsafe.} =
        for part in parts: addGrad(part.target, part.value),
    proc(): BackwardFootprint[Scalar] {.gcsafe.} =
      BackwardFootprint[Scalar](safe: true, reads: extraReads, work: estimate))

proc zeroGrad*(t: Tensor) =
  if t != nil: t.grad = nil

proc zeroGrad*(ts: openArray[Tensor]) =
  for t in ts: zeroGrad(t)

proc attachViewGrad(view, parent: Tensor; meta: ViewMeta) {.gcsafe.} =
  ## Hook enregistré sur `trackViewImpl` : vues différentiables sans copie.
  if not isGradEnabled(): return
  let p = parent
  case meta.kind
  of voReshape:
    let orig = parent.shape
    makeParallelOp(view, @[parent], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = empty(orig)
      gt.copyInto(g)
      emit(p, gt))
  of voTranspose:
    makeParallelOp(view, @[parent], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      emit(p, unsafeTranspose(g.contiguous).contiguous))
  of voSlice:
    let dim = meta.sliceDim
    let a = meta.sliceA
    let b = meta.sliceB
    let pshape = parent.shape
    makeParallelOp(view, @[parent], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = zeros(pshape)
      unsafeSlice(gt, dim, a, b).copyInto(g)
      emit(p, gt))
  of voBroadcast:
    let pshape = parent.shape
    makeParallelOp(view, @[parent], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      emit(p, unbroadcast(g, pshape)))
  of voContiguous:
    makeParallelOp(view, @[parent], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      emit(p, g))

trackViewImpl = attachViewGrad

proc attachViewGrad64(view,parent: TensorF64; meta: ViewMeta) {.gcsafe.} =
  if not isGradEnabled(): return
  let p = parent
  let shape = parent.shape
  case meta.kind
  of voReshape:
    makeOp(view,@[p],proc(g: TensorF64) {.gcsafe.} =
      let gt = emptyOf[float64](shape)
      gt.copyInto(g.detach)
      addGrad(p,gt))
  of voTranspose:
    makeOp(view,@[p],proc(g: TensorF64) {.gcsafe.} =
      addGrad(p,unsafeTranspose(g.detach)))
  of voSlice:
    let dim=meta.sliceDim
    let a=meta.sliceA
    let b=meta.sliceB
    makeOp(view,@[p],proc(g: TensorF64) {.gcsafe.} =
      let gt=zerosOf[float64](shape)
      unsafeSlice(gt,dim,a,b).copyInto(g.detach)
      addGrad(p,gt))
  of voBroadcast:
    makeOp(view,@[p],proc(g: TensorF64) {.gcsafe.} =
      addGrad(p,unbroadcast(g.detach,shape)))
  of voContiguous:
    makeOp(view,@[p],proc(g: TensorF64) {.gcsafe.} = addGrad(p,g))

trackView64Impl = attachViewGrad64

type MixedNode = object
  case wide: bool
  of false: f32: Tensor
  of true: f64: TensorF64

proc node(t: Tensor): MixedNode {.inline.} = MixedNode(wide:false,f32:t)
proc node(t: TensorF64): MixedNode {.inline.} = MixedNode(wide:true,f64:t)
proc key(n: MixedNode): pointer {.inline.} =
  if n.wide: cast[pointer](n.f64) else: cast[pointer](n.f32)

proc mixedOrder(root: MixedNode): seq[MixedNode] =
  ## One global postorder, including repeated/cross-precision edges, O(nodes)
  ## heap traversal rather than recursion. Reject cycles before any gradient
  ## writes. No concurrent commits from heterogeneous callbacks.
  var state = initTable[pointer,uint8]()
  var stack = @[(root,false)]
  while stack.len > 0:
    let (n,expanded) = stack.pop()
    let k = n.key
    if k == nil: continue
    if expanded:
      state[k] = 2
      result.add(n)
      continue
    case state.getOrDefault(k)
    of 2: continue
    of 1: raise newException(TensorError,"backward: cyclic typed graph")
    else: discard
    state[k]=1
    stack.add((n,true))
    if n.wide:
      let t=n.f64
      if t.crossParent != nil: stack.add((node(t.crossParent),false))
      for i in countdown(t.parents.len-1,0):
        stack.add((node(t.parents[i]),false))
    else:
      let t=n.f32
      if t.crossParent != nil: stack.add((node(t.crossParent),false))
      for i in countdown(t.parents.len-1,0):
        stack.add((node(t.parents[i]),false))

proc validateMixed[T](t: TensorOf[T]) =
  checkTensor(t)
  if t.grad != nil and (t.grad.requiresGrad or not t.grad.isContiguous or sameBuffer(t,t.grad)):
    raise newException(TensorError,"backward: unsafe typed gradient destination")
  if t.grad != nil: checkTensor(t.grad)

proc mixedBackward[T](loss,seed: TensorOf[T]) =
  checkTensor(loss)
  if not loss.requiresGrad: raise newException(TensorError,"backward: tensor is not tracked")
  if seed != nil:
    checkTensor(seed)
    if seed.shape != loss.shape: raise newException(TensorError,"backward: incompatible seed")
  let order = mixedOrder(node(loss))
  # Reject gradient buffers aliasing any forward value or each other before
  # committing. Operation adjoints are recreated each call.
  var values = initHashSet[pointer]()
  var gradients = initHashSet[pointer]()
  for n in order:
    if n.wide:
      validateMixed(n.f64)
      values.incl(cast[pointer](n.f64.unsafeStorage))
    else:
      validateMixed(n.f32)
      values.incl(cast[pointer](n.f32.unsafeStorage))
  template checkLeaf(t: untyped) =
    if t.backwardFn == nil and t.grad != nil and t.grad.numel != 0:
      let p = cast[pointer](t.grad.unsafeStorage)
      if p in values or p in gradients:
        raise newException(TensorError,"backward: aliased typed leaf gradient")
      gradients.incl(p)
  for n in order:
    if n.wide: checkLeaf(n.f64)
    else: checkLeaf(n.f32)
  noGrad:
    # Copy an explicit seed so external or accumulated leaf buffers cannot
    # change it during the walk. No tracing of first-order gradient values.
    let initial = if seed == nil: onesOf[T](loss.shape) else: seed.to(T)
    for n in order:
      if n.wide:
        if n.f64.backwardFn != nil: n.f64.grad = nil
      else:
        if n.f32.backwardFn != nil: n.f32.grad = nil
    addGrad(loss,initial)
    for i in countdown(order.len-1,0):
      let n=order[i]
      if n.wide:
        if n.f64.backwardFn != nil and n.f64.grad != nil:
          let bwd=n.f64.backwardFn
          bwd(n.f64.grad)
      else:
        if n.f32.backwardFn != nil and n.f32.grad != nil:
          let bwd=n.f32.backwardFn
          bwd(n.f32.grad)

proc backward*(loss: TensorF64; seed: TensorF64 = nil) =
  mixedBackward(loss,seed)

proc serialBackward(order: seq[Tensor]) =
  for i in countdown(order.len - 1, 0):
    let t = order[i]
    let bwd = t.backwardFn
    if bwd != nil and t.grad != nil: bwd(t.grad)

const
  MinBranchWork = 32768.0
  MaxBranchWork = 32_000_000.0

proc branchWork(work: float64): bool {.inline.} =
  ## Large kernels can saturate the pool by themselves. A graph-level job
  ## would serialize their nested kernels, wasting cores on narrow frontiers.
  ## Conservative bounded scheduling until hardware-specific costs are known.
  work >= MinBranchWork and work < MaxBranchWork

proc parallelPlan(order: seq[Tensor]; footprints: var seq[BackwardFootprint[Scalar]]): bool =
  ## Unknown callbacks are not speculated across, even if marked gcsafe.
  ## Public gradient buffers can alias values/captured inputs: detect storage
  ## identity, not only Tensor identity. Ordered commits handle write/write
  ## ties, but a write/read tie must preserve the original serial interleaving.
  var branching = false
  for t in order:
    var first: Tensor
    for p in t.parents:
      if p == nil or p.backwardFn == nil: continue
      if first == nil: first = p
      elif p != first: branching = true; break
    if branching: break
  if not branching: return false
  var reads = initHashSet[pointer]()
  var writes: seq[Tensor]
  footprints = newSeq[BackwardFootprint[Scalar]](order.len)
  var useful = 0
  for i,t in order:
    if unsafeBuf(t) != nil: reads.incl(cast[pointer](unsafeBuf(t)))
    if t.grad != nil: writes.add(t.grad)
    if t.backwardFn == nil: continue
    if t.prepareBackwardFn == nil: return false
    let f = t.backwardFootprint
    if not f.safe: return false
    footprints[i] = f
    if branchWork(f.work): inc useful
    for r in f.reads:
      if r != nil and unsafeBuf(r) != nil: reads.incl(cast[pointer](unsafeBuf(r)))
    writes.add(f.writes)
  # Tiny graphs and chains remain cheap; two useful candidates must exist.
  if useful < 2: return false
  for w in writes:
    if w != nil and unsafeBuf(w) != nil and cast[pointer](unsafeBuf(w)) in reads:
      return false
  true

proc scheduledBackward(order: seq[Tensor]; footprints: seq[BackwardFootprint[Scalar]];
                       capacity: int) =
  ## Readiness means every downstream consumer has committed, including
  ## duplicate edges. Bounded lookahead finds independent nodes even when
  ## reverse DFS visits a whole branch before its sibling. Prepared results
  ## are committed strictly in the old reverse DFS order. No atomic adds,
  ## changed accumulation order or unbounded frontier of gradient tensors.
  let n = order.len
  var indices = initTable[pointer,int]()
  for i,t in order: indices[cast[pointer](t)] = i
  var pending = newSeq[int](n)
  for t in order:
    for p in t.parents:
      if p != nil: inc pending[indices[cast[pointer](p)]]
  var prepared = newSeq[BackwardCommit](n)
  var reserved = initHashSet[pointer]()
  var staged = 0
  var i = n-1
  while i >= 0:
    let t = order[i]
    if prepared[i] != nil:
      prepared[i]()
      prepared[i] = nil
      dec staged
      let owner = footprints[i].owner
      if owner != nil: reserved.excl(owner)
    elif t.backwardFn != nil and t.grad != nil:
      # If there are insufficient independent jobs, run original kernel on
      # the caller (allowing the kernel itself to use the whole pool).
      var jobs: seq[int]
      var owners = initHashSet[pointer]()
      var work = 0.0
      if staged < capacity-1 and branchWork(footprints[i].work):
        for j in countdown(i, max(0,i-max(64,capacity*4)+1)):
          if jobs.len >= capacity-staged: break
          if pending[j] != 0 or prepared[j] != nil or
             order[j].prepareBackwardFn == nil or order[j].grad == nil or
             not branchWork(footprints[j].work): continue
          let owner = footprints[j].owner
          if owner != nil and (owner in owners or owner in reserved): continue
          jobs.add(j)
          work += footprints[j].work
          if owner != nil: owners.incl(owner)
      if jobs.len >= 2 and jobs[0] == i:
        parallelForWork(jobs.len,work,proc(lo,hi: int) {.gcsafe.} =
          for k in lo..<hi:
            let j = jobs[k]
            let prepare = order[j].prepareBackwardFn
            prepared[j] = prepare(order[j].grad))
        for j in jobs:
          if prepared[j] == nil:
            raise newException(ValueError,"parallel backward: prepare returned no commit")
          let owner = footprints[j].owner
          if owner != nil: reserved.incl(owner)
        staged += jobs.len
        prepared[i]()
        prepared[i] = nil
        dec staged
        if footprints[i].owner != nil: reserved.excl(footprints[i].owner)
      else:
        let bwd = t.backwardFn
        bwd(t.grad)
    for p in t.parents:
      if p != nil: dec pending[indices[cast[pointer](p)]]
    dec i

proc backward*(loss: Tensor, seed: Tensor = nil) =
  ## Rétropropagation depuis `loss`. `seed` = gradient initial (facultatif).
  if loss == nil or not loss.requiresGrad:
    raise newException(ValueError,"backward: tensor is not tracked")
  if seed != nil and seed.shape != loss.shape:
    raise newException(ValueError,"backward: incompatible seed")
  var order: seq[Tensor]
  var state = initTable[pointer,uint8]()
  var stack = @[(loss,false)]
  # Same reverse-DFS commit order as before, but a long F32 prefix of a
  # mixed graph cannot overflow the call stack before discovering a cast.
  while stack.len > 0:
    let (t,expanded)=stack.pop()
    if t == nil: continue
    let key=cast[pointer](t)
    if expanded:
      state[key] = 2
      order.add(t)
      continue
    case state.getOrDefault(key)
    of 2: continue
    of 1: raise newException(TensorError,"backward: cyclic FP32 graph")
    else: discard
    state[key] = 1
    if t.crossParent != nil:
      mixedBackward(loss,seed)
      return
    stack.add((t,true))
    for i in countdown(t.parents.len-1,0):
      stack.add((t.parents[i],false))
  # Validate all destinations before clearing intermediate adjoints.
  for t in order:
    validateMixed(t)
  if seed != nil: checkTensor(seed)
  let initial = if seed == nil: ones(loss.shape) else: seed.to(Scalar)
  # Fresh adjoints for every operation; only leaf gradients accumulate.
  for t in order:
    if t.backwardFn != nil: t.grad = nil
  addGrad(loss,initial)

  let capacity = parallelCapacity()
  var footprints: seq[BackwardFootprint[Scalar]]
  if capacity > 1 and currentExecutionContext().memoryLimit == 0 and
      parallelPlan(order, footprints):
    scheduledBackward(order, footprints, capacity)
  else:
    serialBackward(order)

proc detach*(t: Tensor): Tensor =
  ## Vue sans gradient (aucun parent, même buffer).
  validateGeometry(unsafeBuf(t), t.shape, t.strides, t.offset)
  result = unsafeTensor(unsafeBuf(t), t.shape, t.strides, t.offset)

proc parameter*(shape: openArray[int]): Tensor =
  result = zeros(shape)
  result.requiresGrad = true

proc initParam*(shape: openArray[int], mean = 0.0, std = 1.0): Tensor =
  result = empty(shape)
  result.randomNormalInPlace(mean, std)
  result.requiresGrad = true
