## Phase 2: independently qualify new scheduling, ownership, memory and RNG.
import std/[atomics, math]
import nimml
import nimml/nn/architectures/ssm
import nimml/nn/moe

proc values(shape:openArray[int]; scale=0.1):Tensor =
  result=empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i]=Scalar(scale*sin(float64(i+1)*1.31))

proc same(a,b:Tensor; tol=5e-5) =
  doAssert a.shape==b.shape
  let ac=a.contiguous; let bc=b.contiguous
  for i in 0..<a.numel:
    let x=float64(ac.basePtr[i]); let y=float64(bc.basePtr[i])
    doAssert abs(x-y)<=tol*max(1.0,max(abs(x),abs(y))), "index " & $i & " " & $x & " != " & $y

proc policies() =
  let ctx=newExecutionContext(threads=4,backend=backendScalar,deterministic=true,
    memoryLimit=8192,seed=42)
  let caller=getThreadId()
  var remote:Atomic[int]
  var bufs=newSeq[Buffer](4)
  var draws:array[4,uint32]
  withContext(ctx):
    noGrad:
      parallelForChunks(4,proc(lo,hi:int) {.gcsafe.} =
        doAssert currentExecutionContext()==ctx
        doAssert isDeterministicExecution() and not isGradEnabled()
        doAssert activeIsa()==isaScalar and parallelCapacity()==1
        if getThreadId()!=caller: discard remote.fetchAdd(1)
        for i in lo..<hi:
          bufs[i]=newBuffer(128)
          draws[i]=rngForTask(ctx,17,uint64(i)).nextU32()
      )
    doAssert remote.load()>0 and isGradEnabled()
    doAssert memoryUsed(ctx)>4*128*4
    for i in 0..<4: doAssert draws[i]==rngForTask(ctx,17,uint64(i)).nextU32()
    var caught=false
    try:
      parallelForChunks(4,proc(lo,hi:int) {.gcsafe.} =
        if lo>0: discard newBuffer(4096))
    except MemoryLimitError: caught=true
    doAssert caught
  bufs.setLen(0)
  doAssert memoryUsed(ctx)==0
  # Stress jobs of varying width so dormant workers miss many generations
  # and then rejoin, including shutdown/restart.
  for cycle in 0..<3:
    let p=newThreadPool(7)
    for rep in 0..<60:
      let count=[1,2,9,3,33,8][rep mod 6]
      var seen: array[33,Atomic[int]]
      parallelForChunks(p,count,proc(lo,hi:int) {.gcsafe.} =
        for i in lo..<hi: discard seen[i].fetchAdd(1))
      for i in 0..<count: doAssert seen[i].load()==1
    shutdown(p)
  shutdown(ctx)
  # A surviving buffer must not reference the storage of a destroyed context.
  proc escape():Buffer =
    let c=newExecutionContext(threads=2,memoryLimit=2048)
    withContext(c): result=newBuffer(64)
    shutdown(c)
  var late=escape()
  late.data[0]=42
  late=nil

proc gemmTest(s,m:ExecutionContext) =
  for (r,k,n) in [(1,2049,1027),(3,517,1025),(33,521,1027),(131,257,769),(257,129,257)]:
    let a=values([r,k]); let b=values([k,n])
    let y1=full([r,n],0.2); let y2=full([r,n],0.2)
    withContext(s): matmulAccum(y1,a,b)
    withContext(m): matmulAccum(y2,a,b)
    same(y1,y2)
    withContext(m): matmul(y2,a,b)
    for i in [0,r-1]:
      for j in [0,n-1]:
        var v=0.0
        for z in 0..<k: v+=float64(a[i,z])*float64(b[z,j])
        doAssert abs(float64(y2[i,j])-v)<1e-4*max(1.0,abs(v))
    let bt=b.transpose.contiguous
    withContext(m): matmulBA(y1,a,bt)
    same(y1,y2)

proc scanTest(s,m:ExecutionContext) =
  let B=1; let T=1031; let D=3; let N=32
  let a=full([B,T,D,N],0.98)
  let bu=values(a.shape); let c=values([B,T,N]); let h0=values([B,D,N])
  let x=values([B,T,D]); let skip=values([D])
  let y1=zeros(x.shape); let y2=zeros(x.shape); let y3=zeros(x.shape)
  let h1=zeros(a.shape); let h2=zeros(a.shape); let h3=zeros(a.shape)
  withContext(s):
    ssmScanSequential(y1,a,bu,c,skip,x,h0,h1)
    ssmScanParallel(y2,a,bu,c,skip,x,h0,h2)
  withContext(m): ssmScanParallel(y3,a,bu,c,skip,x,h0,h3)
  same(y1,y2); same(h1,h2); same(y2,y3,0); same(h2,h3,0)
  # Wide incremental scan exercises the worker pool; independent reference.
  let aa=full([2,1027,33],0.7); let bb=values(aa.shape)
  let cc=values([2,33]); let xx=values([2,1027]); let dd=values([1027])
  let hh1=values(aa.shape); let hh2=values(aa.shape)
  let yy1=zeros(xx.shape); let yy2=zeros(xx.shape)
  withContext(s): ssmScanStep(yy1,hh1,aa,bb,cc,dd,xx)
  withContext(m): ssmScanStep(yy2,hh2,aa,bb,cc,dd,xx)
  same(hh1,hh2,0); same(yy1,yy2,0)
  # Discretization, packing and depthwise-conv adjoints.
  let al=values([7,33]); let dt=full([2,257,7],0.3); let bs=values([2,257,33])
  let aa1=zeros([2,257,7,33]); let aa2=zeros(aa1.shape)
  let bb1=zeros(aa1.shape); let bb2=zeros(aa1.shape)
  let bu1=zeros(aa1.shape); let bu2=zeros(aa1.shape)
  for kind in [zohMamba,zohExact]:
    withContext(s):
      discretizeZohDiag(al,dt,bs,aa1,bb1,kind)
      packBuX(bb1,dt,bu1)
    withContext(m):
      discretizeZohDiag(al,dt,bs,aa2,bb2,kind)
      packBuX(bb2,dt,bu2)
    same(aa1,aa2,0); same(bb1,bb2,0); same(bu1,bu2,0)
  let cx=values([2,257,67]); let cw=values([67,5]); let cy=values(cx.shape)
  let out1=zeros(cx.shape); let out2=zeros(cx.shape)
  let gx1=full(cx.shape,0.2); let gx2=full(cx.shape,0.2)
  let gw1=full(cw.shape,0.3); let gw2=full(cw.shape,0.3)
  withContext(s):
    causalConv1dForward(out1,cx,cw,67,5)
    causalConv1dBackward(gx1,gw1,cy,cx,cw,67,5)
  withContext(m):
    causalConv1dForward(out2,cx,cw,67,5)
    causalConv1dBackward(gx2,gw2,cy,cx,cw,67,5)
  same(out1,out2,0); same(gx1,gx2,0); same(gw1,gw2,0)
  let l=ssmBlock(ssmConfig(32,nState=17,expand=2,convKernel=3,scan=sskSequential))
  let inp=values([2,65,32]); let g=values(inp.shape)
  var f1,f2,d1,d2:Tensor
  var gs:seq[Tensor]
  withContext(s):
    zeroLayerGrads(l); f1=forward(l,inp); d1=backward(l,g)
    for t in l.grads:
      let copy=empty(t.shape); copy.copyInto(t); gs.add(copy)
  withContext(m):
    zeroLayerGrads(l); f2=forward(l,inp); d2=backward(l,g)
  same(f1,f2); same(d1,d2)
  for i,t in l.grads: same(gs[i],t,2e-4)

proc moeTest(s,m:ExecutionContext) =
  # All experts active, including capacity drops, stable router noise and shared expert.
  var cfg=moeConfig(32,64,4,topK=4,ffn=ffSwiGlu)
  cfg.capacityFactor=0.75
  cfg.routerNoise=0.02
  cfg.sharedExpert=true
  let l=moeFfn(cfg)
  let x=values([2,33,32]); let gy=values(x.shape)
  var a,b,da,db:Tensor; var gs:seq[Tensor]
  # Use independent identically seeded contexts for stochastic router parity.
  let rs=newExecutionContext(threads=1,backend=backendScalar,seed=111)
  let rm=newExecutionContext(threads=m.threads,backend=backendScalar,seed=111)
  withContext(rs):
    zeroLayerGrads(l); a=forward(l,x); da=backward(l,gy)
    for t in l.grads:
      let copy=empty(t.shape); copy.copyInto(t); gs.add(copy)
  withContext(rm):
    zeroLayerGrads(l); b=forward(l,x); db=backward(l,gy)
  same(a,b); same(da,db)
  for i,t in l.grads: same(gs[i],t,2e-4)
  shutdown(rs); shutdown(rm)
  # Public parameter tying must fall back, including aliasing gradients.
  l.training=false
  l.experts[1]=l.experts[0]
  withContext(s): a=forward(l,x)
  withContext(m): b=forward(l,x)
  same(a,b)

type Probe=ref object of Layer
  caller:int
  forwardRemote, backwardRemote:Atomic[int]
method parallelGraphSafe(l:Probe):bool=true
method forwardCtx(l:Probe,x:Tensor):tuple[y:Tensor,ctx:LayerCtx] =
  if getThreadId()!=l.caller: discard l.forwardRemote.fetchAdd(1)
  (x,LayerCtx())
method backwardCtx(l:Probe,ctx:LayerCtx,g:Tensor):Tensor =
  if getThreadId()!=l.caller: discard l.backwardRemote.fetchAdd(1)
  g

proc graphTest(s,m:ExecutionContext) =
  let a=Probe(caller:getThreadId()); let b=Probe(caller:getThreadId())
  let g=graph()
  let x=g.input()
  let u=g.node(a,x); let v=g.node(b,x)
  discard g.output(g.add(u,v))
  let cg=g.compile()
  let inp=values([257,257]); let grad=values(inp.shape)
  var y1,y2,dx1,dx2:Tensor
  withContext(s): y1=forward(cg,inp,false); dx1=backward(cg,grad)
  withContext(m): y2=forward(cg,inp,false); dx2=backward(cg,grad)
  same(y1,y2,0); same(dx1,dx2,0)
  doAssert a.forwardRemote.load()+b.forwardRemote.load()>0
  doAssert a.backwardRemote.load()+b.backwardRemote.load()>0
  # Shared layer, not safe to run simultaneously.
  a.forwardRemote.store(0); a.backwardRemote.store(0)
  let tied=graph(); let z=tied.input(); let p=tied.node(a,z); let q=tied.node(a,z)
  discard tied.output(tied.add(p,q))
  let ct=tied.compile()
  withContext(m): discard forward(ct,inp,false); discard backward(ct,grad)
  doAssert a.forwardRemote.load()==0 and a.backwardRemote.load()==0
  # Real layers (shared predecessor, distinct gradient storage).
  let l1=seqLinear(65,67); let l2=seqLinear(65,67)
  let real=graph(); let ri=real.input()
  let r1=real.node(l1,ri); let r2=real.node(l2,ri)
  discard real.output(real.add(r1,r2))
  let cr=real.compile()
  let xx=values([129,65]); let gg=values([129,67])
  var saved:seq[Tensor]
  withContext(s):
    zeroLayerGrads(l1); zeroLayerGrads(l2)
    y1=forward(cr,xx,false); dx1=backward(cr,gg)
    for t in l1.grads & l2.grads:
      let cp=empty(t.shape); cp.copyInto(t); saved.add(cp)
  withContext(m):
    zeroLayerGrads(l1); zeroLayerGrads(l2)
    y2=forward(cr,xx,false); dx2=backward(cr,gg)
  same(y1,y2); same(dx1,dx2)
  for i,t in l1.grads & l2.grads: same(saved[i],t)

policies()
for backend in [backendScalar,backendAuto]:
  let s=newExecutionContext(threads=1,backend=backend,deterministic=true)
  let m=newExecutionContext(threads=4,backend=backend,deterministic=true)
  try:
    gemmTest(s,m); scanTest(s,m); moeTest(s,m); graphTest(s,m)
  finally:
    shutdown(s); shutdown(m)
shutdownPool()
echo "test_multicore_phase2: OK"
