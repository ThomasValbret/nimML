## Ordered DAG backward: real workers, nonadjacent branches, ties, legacy
## barriers, externally aliased grad buffers, bridge and memory fallback.
import std/[atomics, math]
import nimml
import nimml/nn/layers/[activation, dense_fused, sequence_linear, dropout]

proc tracked(shape: openArray[int]; v = 1.0'f32): Tensor =
  result = full(shape,v)
  result.requiresGrad = true

proc close(a,b:Tensor; tol = 2e-5'f32) =
  doAssert a != nil and b != nil and a.shape == b.shape
  for i in 0..<a.numel:
    let x=a.basePtr[i]; let y=b.basePtr[i]
    doAssert abs(x-y)<=tol*(1+max(abs(x),abs(y))), $i & ": " & $x & " != " & $y

proc snapshot(x:Tensor):Tensor =
  result=empty(x.shape); result.copyInto(x)

type Probe = ref object
  caller: int
  remote: Atomic[int]
  calls: Atomic[int]

proc probe(x:Tensor; p:Probe; coefficient:Scalar; extra:Tensor=nil; work=1e6):Tensor =
  result=empty(x.shape); result.copyInto(x)
  let extraReads = if extra==nil: @[] else: @[extra]
  makeParallelOp(result,@[x],proc(g:Tensor; emit:GradEmitter) {.gcsafe.} =
    if getThreadId()!=p.caller: discard p.remote.fetchAdd(1)
    discard p.calls.fetchAdd(1)
    let d=empty(g.shape)
    if extra==nil: d.scaleInto(g,coefficient)
    else: d.mulInto(g,extra)
    emit(x,d), extraReads=extraReads,work=work)

proc exercise(threads:int; memoryLimit=0; legacy=false; aliasRead=false):tuple[grad:Tensor,remote,calls:int] =
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true,memoryLimit=memoryLimit)
  let p=Probe(caller:getThreadId())
  withContext(ctx):
    let x=tracked([65537])
    let a=probe(x,p,1e10'f32)
    let b=probe(x,p,-1e10'f32)
    # Distinct forward read, optionally also the destination of accumulation.
    let extra=full(x.shape,1.0'f32)
    let c=probe(x,p,1.0'f32,extra)
    if aliasRead: x.grad=extra
    let ab=a+b
    let root=(ab+c)+b  # repeated parent edge through b; cancellation/order
    let loss=if legacy:
      let outp=empty(root.shape)
      makeOp(outp,@[root],proc(g:Tensor) {.gcsafe.} =
        doAssert getThreadId()==p.caller
        addGrad(root,g))
      outp
    else: root
    backward(loss)
    result.grad=snapshot(x.grad)
    result.remote=p.remote.load()
    result.calls=p.calls.load()
  shutdown(ctx)

let reference=exercise(1)
for n in [2,3,4,8]:
  let result=exercise(n)
  doAssert result.calls==3 and result.remote>0, "no actual worker dispatch"
  close(reference.grad,result.grad,0)
# Legacy and memory budget never run user opted-in callbacks on workers.
for (budget,legacy,aliasRead) in [(0,true,false),(16*1024*1024,false,false),(0,false,true)]:
  let a=exercise(1,budget,legacy,aliasRead)
  let b=exercise(4,budget,legacy,aliasRead)
  doAssert b.remote==0 and b.calls==3
  close(a.grad,b.grad,0)

block preferKernelForLargeWork:
  let ctx=newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let x=tracked([65537]); let p=Probe(caller:getThreadId())
    let a=probe(x,p,2.0'f32,work=1e8)
    let b=probe(x,p,3.0'f32,work=1e8)
    backward(a+b)
    doAssert p.calls.load()==2 and p.remote.load()==0
    close(x.grad,full(x.shape,5.0'f32),0)
  shutdown(ctx)

proc pureGraph(threads:int; backend:BackendKind):seq[Tensor] =
  let ctx=newExecutionContext(threads=threads,backend=backend,seed=13,deterministic=true)
  withContext(ctx):
    let x=tracked([127,131],0.17)
    let w=tracked([131,129],0.011)
    let v=tracked([131,129],-0.007)
    let bias=tracked([1,129],0.05)
    let a=mm(x,w)+bias
    let b=mm(x,v)+bias
    let h=tanh(a)*sigmoid(b)
    let view=h.transpose.slice(0,7,125).contiguous
    let loss=meanT(view)+meanT(h+h)
    backward(loss,full([1],0.37))
    for t in [x,w,v,bias]: result.add(snapshot(t.grad))
    backward(loss,full([1],0.37))
    for i,t in [x,w,v,bias]: close(t.grad,result[i]*2.0'f32)
    # reset leaf grads; intermediate adjoints must be fresh
    zeroGrad([x,w,v,bias]); backward(loss,full([1],0.37))
    for i,t in [x,w,v,bias]: close(t.grad,result[i])
  shutdown(ctx)
for backend in [backendScalar,backendAuto]:
  let a=pureGraph(1,backend)
  for n in [2,4,8]:
    let b=pureGraph(n,backend)
    for i in 0..<a.len: close(a[i],b[i])

proc bridgedGraph(threads:int; tied:bool):seq[Tensor] =
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true,seed=34)
  withContext(ctx):
    setGlobalSeed(34)
    let l1=dense(128,96)
    let l2=dense(128,96)
    let l3=denseFused(128,96,daTanh)
    let l4=seqLinear(128,96)
    if tied:
      # Share canonical parameter identity/storage across distinct layers.
      l2.pW=l1.pW; l2.W=l1.W
      installParameterSlots(l2,[l1.pW,l2.pB])
    for l in [Layer(l1),Layer(l2),Layer(l3),Layer(l4)]: bindAutograd(l)
    let x=tracked([127,128],0.02)
    let a=applyLayer(l1,x)
    let b=applyLayer(l2,x)
    let c=applyLayer(l3,x)
    let d=applyLayer(l4,x)
    let e=applyLayer(l1,x) # same mutable layer, different forward ctx
    let act=activationLayer("gelu")
    bindAutograd(act)
    let drop=dropoutLayer(0.15)
    bindAutograd(drop)
    let y=applyLayer(act,a+b)+applyLayer(drop,c)+d+e
    let loss=meanT(y)
    backward(loss)
    result.add(snapshot(x.grad))
    for l in [Layer(l1),Layer(l2),Layer(l3),Layer(l4)]:
      for i,p in l.params:
        doAssert p.grad != nil
        close(l.grads[i],p.grad)
        result.add(snapshot(p.grad))
    backward(loss)
    close(x.grad,result[0]*2.0'f32)
    var j=1
    for l in [Layer(l1),Layer(l2),Layer(l3),Layer(l4)]:
      for p in l.params:
        close(p.grad,result[j]*2.0'f32); inc j
  shutdown(ctx)
for tied in [false,true]:
  let a=bridgedGraph(1,tied)
  for n in [2,4,8]:
    let b=bridgedGraph(n,tied)
    for i in 0..<a.len: close(a[i],b[i])

# An autograd-bound compiled graph may also trace safe independent nodes in
# parallel. Validate result, parameter and input gradients across budgets.
proc compiled(threads:int):seq[Tensor] =
  let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
  withContext(ctx):
    setGlobalSeed(78)
    let l1=dense(128,128); let l2=dense(128,128)
    bindAutograd(l1); bindAutograd(l2)
    let builder=graph(); let z=builder.input()
    let a=builder.node(l1,z); let b=builder.node(l2,z)
    discard builder.output(builder.add(a,b))
    let g=builder.compile()
    let x=tracked([127,128],0.04)
    let y=forward(g,x,true)
    backward(meanT(y))
    result = @[snapshot(y),snapshot(x.grad),snapshot(l1.W.grad),snapshot(l2.W.grad)]
  shutdown(ctx)
let baseline=compiled(1); let parallel=compiled(4)
for i in 0..<baseline.len: close(baseline[i],parallel[i])
# Explicit bridge instrumentation: graph forward and backward really reach
# worker threads for independent opted-in layers, not just numerical parity.
type ProbeLayer=ref object of Layer
  caller:int
  fwdRemote,bwdRemote:Atomic[int]
method parallelGraphSafe(l:ProbeLayer):bool = true
method parallelAutogradSafe(l:ProbeLayer):bool = true
method forwardCtx(l:ProbeLayer,x:Tensor):tuple[y:Tensor,ctx:LayerCtx] =
  if getThreadId()!=l.caller: discard l.fwdRemote.fetchAdd(1)
  (snapshot(x),LayerCtx())
method backwardCtx(l:ProbeLayer,ctx:LayerCtx,gy:Tensor):Tensor =
  if getThreadId()!=l.caller: discard l.bwdRemote.fetchAdd(1)
  snapshot(gy)
block realLayerWorkers:
  let ctx=newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let a=ProbeLayer(caller:getThreadId()); let b=ProbeLayer(caller:getThreadId())
    bindAutograd(a); bindAutograd(b)
    let builder=graph(); let z=builder.input()
    let x1=builder.node(a,z); let x2=builder.node(b,z)
    discard builder.output(builder.add(x1,x2))
    let g=builder.compile()
    let x=tracked([65537])
    backward(forward(g,x,true))
    doAssert a.fwdRemote.load()+b.fwdRemote.load()>0
    doAssert a.bwdRemote.load()+b.bwdRemote.load()>0
    close(x.grad,full(x.shape,2.0'f32),0)
  shutdown(ctx)
template rejectGradient(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

block gradientDestinationSafety:
  let x = tracked([2,2])
  let y = x+x
  x.grad = ones([1])
  rejectGradient: backward(y)
  doAssert y.grad == nil and x.grad[0] == 1
  x.grad = unsafeTranspose(ones([2,2]))
  rejectGradient: addGrad(x,ones(x.shape))
  x.grad = x.detach
  rejectGradient: addGrad(x,ones(x.shape))
  doAssert x[0,0] == 1
  x.grad = ones(x.shape)
  let g = x.grad
  addGrad(x,g)
  doAssert x.grad == g and g[0,0] == 2

block overlappingGradientSource:
  let x = tracked([4])
  let storage = ones([5])
  for i in 0..<5: storage[i] = Scalar(i+1)
  x.grad = unsafeSlice(storage,0,1,5)
  addGrad(x,unsafeSlice(storage,0,0,4))
  for i in 0..<4: doAssert x.grad[i] == Scalar(2*i+3)

block rejectFp32Cycle:
  let x = tracked([1])
  let y = x+x
  attachOp(x,@[y],proc(g:Tensor) {.gcsafe.} = discard)
  rejectGradient: backward(y)
  doAssert x.grad == nil and y.grad == nil
  attachOp(x,newSeq[Tensor](),nil)

shutdownPool()
echo "test_autograd_parallel: OK"
