## CPU multicore: worker execution, backend propagation and numerical parity.
import std/[atomics, math, tables]
import nimml
import nimml/nn/layers/attention/dense
import nimml/nn/layers/attention/online
import nimml/nn/architectures/ssm
import nimml/nn/architectures/transformer/kv_paged

proc values(shape: openArray[int], scale = 0.125): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i+1)*1.31))

proc same(a,b: Tensor; tol = 2e-5) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<ac.numel:
    let x = float64(ac.basePtr[i])
    let y = float64(bc.basePtr[i])
    doAssert abs(x-y) <= tol * max(1.0, max(abs(x),abs(y))), "index " & $i

proc testPool(ctx: ExecutionContext) =
  var hits, remoteHits, badIsa: Atomic[int]
  let caller = getThreadId()
  withContext(ctx):
    parallelForWork(32, 1_000_000.0, proc(lo,hi: int) {.gcsafe.} =
      if activeIsa() != ctx.isa: discard badIsa.fetchAdd(1)
      if getThreadId() != caller: discard remoteHits.fetchAdd(hi-lo)
      discard hits.fetchAdd(hi-lo))
    doAssert hits.load() == 32
    doAssert badIsa.load() == 0
    doAssert remoteHits.load() > 0
    remoteHits.store(0)
    parallelForWork(32, 1.0, proc(lo,hi: int) {.gcsafe.} =
      if getThreadId() != caller: discard remoteHits.fetchAdd(hi-lo))
    doAssert remoteHits.load() == 0

proc testGemm(serial, multi: ExecutionContext) =
  for (m,k,n) in [(1, 769, 1025), (9, 513, 401), (129, 257, 65)]:
    let a = values([m,k])
    let b = values([k,n])
    let x = full([m,n], 0.25)
    let y = full([m,n], 0.25)
    withContext(serial):
      matmulAccum(x,a,b)
    withContext(multi):
      matmulAccum(y,a,b)
    same(x,y)
    withContext(serial): matmul(x,a,b)
    withContext(multi): matmul(y,a,b)
    same(x,y)
    # Independent scalar oracle for representative cells, including tails.
    for i in [0,m-1]:
      for j in [0,n-1]:
        var v = 0.0
        for z in 0..<k: v += float64(a[i,z])*float64(b[z,j])
        doAssert abs(float64(y[i,j])-v) < 1e-4*max(1.0,abs(v))

proc testQuant(serial,multi: ExecutionContext) =
  let l = seqLinear(513, 259)
  l.params[0].copyInto(values([513,259]))
  l.params[1].copyInto(values([259]))
  for bits in [4,8]:
    let q = quantizedLinear(l, bits)
    for shape in [@[1,513], @[2,3,513], @[0,513]]:
      let x = values(shape)
      var a,b: Tensor
      withContext(serial): a = forward(q,x)
      withContext(multi): b = forward(q,x)
      same(a,b)
      if x.numel > 0:
        for j in [0,258]:
          var v = 0.0
          for i in 0..<513:
            let pos = i*259+j
            let code = if bits == 8: int(q.codes[pos])-127
                       elif pos mod 2 == 0: int(q.codes[pos div 2] and 15'u8)-7
                       else: int(q.codes[pos div 2] shr 4)-7
            v += float64(x.basePtr[i])*float64(code)
          let expected = v*float64(q.scales[j])+float64(q.bias.basePtr[j])
          doAssert abs(float64(b.basePtr[j])-expected) <= 1e-4*max(1.0,abs(expected))

proc testAttention(serial,multi: ExecutionContext) =
  for kernel in [akDense,akOnline]:
    for kv in [1,2,4]:
      let l = attention(32,4,kv,causal=true,window=17,kernel=kernel,tileSize=7)
      let x = values([2,65,32])
      let gy = values(x.shape,0.07)
      var a,b,da,db: Tensor
      var grads: seq[Tensor]
      withContext(serial):
        zeroLayerGrads(l)
        a = l.forwardMasked(x,@[65,0])
        da = backward(l,gy)
        for g in l.grads:
          let snapshot = empty(g.shape)
          snapshot.copyInto(g)
          grads.add(snapshot)
      withContext(multi):
        zeroLayerGrads(l)
        b = l.forwardMasked(x,@[65,0])
        db = backward(l,gy)
      same(a,b)
      same(da,db)
      for i,g in l.grads: same(grads[i],g)
      for i in 65*32..<b.numel: doAssert b.basePtr[i] == 0

proc testSsm(serial,multi: ExecutionContext) =
  let a = full([2,65,33,16], 0.625)
  let b = values(a.shape)
  let c = values([2,65,16])
  let h0 = values([2,33,16])
  let skip = values([33])
  let x = values([2,65,33])
  let y1 = zeros(x.shape)
  let y2 = zeros(x.shape)
  let h1 = zeros(a.shape)
  let h2 = zeros(a.shape)
  for assoc in [false,true]:
    withContext(serial):
      if assoc: ssmScanParallel(y1,a,b,c,skip,x,h0,h1)
      else: ssmScanSequential(y1,a,b,c,skip,x,h0,h1)
    withContext(multi):
      if assoc: ssmScanParallel(y2,a,b,c,skip,x,h0,h2)
      else: ssmScanSequential(y2,a,b,c,skip,x,h0,h2)
    same(y1,y2)
    same(h1,h2)
  withContext(serial):
    ssmScanSequential(y1,a,b,c,skip,x,h0,h1)
  same(y1,y2)
  same(h1,h2)
  let gy = values(x.shape)
  let ga1 = full(a.shape,0.01); let ga2 = full(a.shape,0.01)
  let gb1 = full(a.shape,0.01); let gb2 = full(a.shape,0.01)
  let gc1 = full(c.shape,0.01); let gc2 = full(c.shape,0.01)
  let gd1 = full(skip.shape,0.01); let gd2 = full(skip.shape,0.01)
  let gx1 = full(x.shape,0.01); let gx2 = full(x.shape,0.01)
  let gh1 = full(h0.shape,0.01); let gh2 = full(h0.shape,0.01)
  withContext(serial):
    ssmScanSequentialBwd(gy,a,b,c,skip,x,h0,h1,ga1,gb1,gc1,gd1,gx1,gh1)
  withContext(multi):
    ssmScanSequentialBwd(gy,a,b,c,skip,x,h0,h1,ga2,gb2,gc2,gd2,gx2,gh2)
  for (p,q) in [(ga1,ga2),(gb1,gb2),(gc1,gc2),(gd1,gd2),(gx1,gx2),(gh1,gh2)]:
    same(p,q)

proc testPaged(serial,multi: ExecutionContext) =
  let l = attention(32,4,2,causal=true,window=17)
  l.training = false
  for ring in [false,true]:
    let c1 = newPagedKVCache(l,2,67,pageSize=7,ring=ring)
    let c2 = newPagedKVCache(l,2,67,pageSize=7,ring=ring)
    let x = values([2,65,32])
    var a,b: Tensor
    withContext(serial): a = cachedPrefill(l,x,c1,0)
    withContext(multi): b = cachedPrefill(l,x,c2,0)
    same(a,b)
    for _ in 0..<(if ring: 9 else: 2):
      let token = values([2,1,32])
      withContext(serial): a = cachedStep(l,token,c1,0)
      withContext(multi): b = cachedStep(l,token,c2,0)
      same(a,b)
    doAssert c1.materializeCalls == 0 and c2.materializeCalls == 0

proc testOptim(serial,multi: ExecutionContext) =
  for kind in [oSGD,oRMSProp,oAdam,oAdamW]:
    proc build(kind: OptKind): Optimizer =
      case kind
      of oSGD: sgd(lr=0.01,momentum=0.9,wd=0.01)
      of oRMSProp: rmsprop(lr=0.01,wd=0.01)
      of oAdam: adam(lr=0.01,wd=0.01)
      of oAdamW: adamw(lr=0.01,wd=0.01)
    let o1 = build(kind)
    let o2 = build(kind)
    let p1 = values([65539])
    let p2 = values([65539])
    for i in 0..<3:
      let g1 = values(p1.shape,0.07)
      let g2 = values(p2.shape,0.07)
      withContext(serial):
        if i == 0: step(o1,[p1],[g1])
        else: fusedStep(o1,[p1],[g1])
      withContext(multi):
        if i == 0: step(o2,[p2],[g2])
        else: fusedStep(o2,[p2],[g2])
      same(p1,p2)
      same(g1,g2)
      for k,t in o1.stateM: same(t,o2.stateM[k])
      for k,t in o1.stateV: same(t,o2.stateV[k])

for backend in [backendScalar,backendAuto]:
  let serial = newExecutionContext(threads=1,backend=backend,deterministic=true)
  for threads in [2,3,4]:
    let multi = newExecutionContext(threads=threads,backend=backend,deterministic=true)
    try:
      testPool(multi)
      testGemm(serial,multi)
      testQuant(serial,multi)
      testAttention(serial,multi)
      testSsm(serial,multi)
      testPaged(serial,multi)
      testOptim(serial,multi)
    finally:
      shutdown(multi)
  shutdown(serial)
shutdownPool()
echo "test_multicore: OK"
