## Independent historical arithmetic oracles and cross-budget parity.
import std/[algorithm, math, tables]
import nimml

proc values(shape: openArray[int]; seed: uint64): Tensor =
  result = empty(shape)
  let r = newRng(seed)
  for i in 0..<result.numel:
    result.basePtr[i] = r.nextF32()-0.5'f32

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    doAssert cast[uint32](a.basePtr[i]) == cast[uint32](b.basePtr[i]),
      "index " & $i & ": " & $a.basePtr[i] & " != " & $b.basePtr[i]

# Former k-means++ and Lloyd implementation, retained only as a regression
# oracle. Includes the original float64 inertia and weighted RNG selection.
proc referenceKMeans(X: Tensor, k: int, iters = 50, rng: Rng = nil): KMeans =
  doAssert X.shape.len == 2 and k >= 1 and k <= X.shape[0]
  let N = X.shape[0]
  let D = X.shape[1]
  let r = if not rng.isNil: rng else: globalRng()
  result.k = k
  result.centers = zeros([k, D])
  let pc = result.centers.basePtr

  # ---------- k-means++ ----------
  let first = r.choice(N)
  for j in 0..<D: pc[j] = X.basePtr[first * D + j]
  var minD = zeros([N])
  for c in 1..<k:
    let norms = zeros([N])
    sqRowNorms(X, norms)
    var cT = zeros([D, c])
    for cc in 0..<c:
      for j in 0..<D: cT.basePtr[j * c + cc] = pc[cc * D + j]
    var xc = zeros([N, c])
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pn = norms.basePtr
    let pmd = minD.basePtr
    for i in 0..<N:
      var best = Inf
      for cc in 0..<c:
        var cn: Scalar = 0
        for j in 0..<D: cn += pc[cc * D + j] * pc[cc * D + j]
        let d = pn[i] + cn - 2.0'f32 * pxc[i * c + cc]
        if d < best: best = d
      if c == 1 or best < pmd[i]: pmd[i] = best
    var tot: float64 = 0
    for i in 0..<N: tot += float64(pmd[i])
    var target = float64(r.nextF32()) * tot
    var pick = N - 1
    for i in 0..<N:
      target -= float64(pmd[i])
      if target <= 0: pick = i; break
    for j in 0..<D: pc[c * D + j] = X.basePtr[pick * D + j]

  # ---------- Lloyd ----------
  var assign = newSeq[int](N)
  for i in 0..<N: assign[i] = -1
  var cNorm = zeros([k])
  var xNorm = zeros([N])
  var cT = zeros([D, k])
  var xc = zeros([N, k])
  var dists = zeros([N, k])
  for it in 0..<iters:
    result.nIter = it + 1
    sqRowNorms(result.centers, cNorm)
    sqRowNorms(X, xNorm)
    for cc in 0..<k:
      for j in 0..<D: cT.basePtr[j * k + cc] = pc[cc * D + j]
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pd = dists.basePtr
    let pxn = xNorm.basePtr
    let pcn = cNorm.basePtr
    for i in 0..<N:
      for cc in 0..<k:
        pd[i*k+cc] = pxn[i] + pcn[cc] - 2.0'f32*pxc[i*k+cc]
    let pdp = dists.basePtr
    var changed = false
    var inertia: float64 = 0
    for i in 0..<N:
      var best = 0
      var bv = pdp[i * k]
      for cc in 1..<k:
        if pdp[i * k + cc] < bv: bv = pdp[i * k + cc]; best = cc
      if assign[i] != best: changed = true
      assign[i] = best
      inertia += float64(bv)
    result.inertia = Scalar(inertia)
    if not changed: break
    var counts = newSeq[int](k)
    for cc in 0..<k*D: pc[cc] = 0.0'f32
    for i in 0..<N:
      let a = assign[i]
      inc counts[a]
      let pxi = offsetPtr(X.basePtr, i * D)
      axpyPS(offsetPtr(pc, a * D), pxi, 1.0'f32, D)
    for cc in 0..<k:
      if counts[cc] > 0:
        let inv = 1.0'f32 / Scalar(counts[cc])
        scalePS(offsetPtr(pc, cc * D), offsetPtr(pc, cc * D), inv, D)
      else:
        # centre vide : réinitialiser sur un point aléatoire
        let pick = r.choice(N)
        for j in 0..<D: pc[cc * D + j] = X.basePtr[pick * D + j]

proc referenceKnn(m: KNN,q: Tensor,classify: bool): Tensor =
  let nt = m.X.shape[0]
  let nq = q.shape[0]
  let trans = empty([m.X.shape[1],nt])
  transpose2D(trans,m.X)
  let cross = zeros([nq,nt])
  matmul(cross,q,trans)
  let qNorm = zeros([nq]); let tNorm = zeros([nt])
  sqRowNorms(q,qNorm); sqRowNorms(m.X,tNorm)
  let d = empty(cross.shape)
  for i in 0..<nq:
    for j in 0..<nt:
      d.basePtr[i*nt+j] = qNorm.basePtr[i]+tNorm.basePtr[j]-2.0'f32*cross.basePtr[i*nt+j]
  exact(knnDistances(m,q),d)
  result = empty([q.shape[0],1])
  for i in 0..<q.shape[0]:
    var order = newSeq[int](nt)
    for j in 0..<nt: order[j] = j
    let row = offsetPtr(d.basePtr,i*nt)
    order.sort(proc(a,b: int): int = cmp(row[a],row[b]))
    if classify:
      var labs = newSeq[int](m.k)
      for j in 0..<m.k: labs[j] = int(m.y.basePtr[order[j]])
      labs.sort()
      var best = labs[0]
      var count = 0
      for candidate in labs:
        var c = 0
        for lab in labs:
          if lab == candidate: inc c
        if c > count: best = candidate; count = c
      result.basePtr[i] = Scalar(best)
    else:
      var sum: Scalar = 0
      for j in 0..<m.k: sum += m.y.basePtr[order[j]]
      result.basePtr[i] = sum/Scalar(m.k)

proc convHelpers(n,c,h,w,kh,kw,sh,sw,ph,pw: int) =
  let ho = (h+2*ph-kh) div sh+1
  let wo = (w+2*pw-kw) div sw+1
  let x = values([n,c,h,w],123)
  let refCols = zeros([n*ho*wo,c*kh*kw])
  let refDx = zeros(x.shape)
  let g = values(refCols.shape,99)
  var col = 0
  for b in 0..<n:
    for oh in 0..<ho:
      for ow in 0..<wo:
        for ch in 0..<c:
          for a in 0..<kh:
            for z in 0..<kw:
              let ih = oh*sh+a-ph
              let iw = ow*sw+z-pw
              if ih >= 0 and ih < h and iw >= 0 and iw < w:
                let at = ((b*c+ch)*h+ih)*w+iw
                refCols.basePtr[col] = x.basePtr[at]
                refDx.basePtr[at] += g.basePtr[col]
              inc col
  echo "im2col ", n, " ", c
  exact(im2col(x,kh,kw,sh,sw,ph,pw,ho,wo),refCols)
  echo "col2im ", n, " ", c
  exact(col2im(g,n,c,h,w,kh,kw,sh,sw,ph,pw,ho,wo),refDx)
  let flat = nchw2nhwcFlat(x,n,c,h,w)
  for b in 0..<n:
    for ch in 0..<c:
      for p in 0..<h*w:
        doAssert flat.basePtr[(b*h*w+p)*c+ch] == x.basePtr[(b*c+ch)*h*w+p]
  exact(nhwc2nchw(flat,n,h,w,c),x)

proc optimizer(kind: OptKind): Optimizer =
  case kind
  of oSGD: sgd(lr=0.01,momentum=0.9,wd=0.01)
  of oRMSProp: rmsprop(wd=0.01)
  of oAdam: adam(wd=0.01)
  of oAdamW: adamw(wd=0.01)

proc optTest(kind: OptKind; n: int; alias = false) =
  let p = values([n],123)
  let q = empty(p.shape); q.copyInto(p)
  let g = if alias: p else: values([n],321)
  let h = if alias: q else: values([n],321)
  let o = optimizer(kind); let r = optimizer(kind)
  o.warmState([p]); r.warmState([q])
  for i in 0..<3:
    if not alias:
      g.copyInto(values([n],uint64(i+1))); h.copyInto(g)
    let threshold = if i == 0: 0.0'f32 else: 0.5'f32
    let zeroAfter = i != 1
    o.fusedStep([p],[g],threshold,zeroAfter)
    if threshold > 0: discard clipGradNorm([q],[h],threshold)
    r.step([q],[h])
    if zeroAfter: h.fill(0)
    exact(p,q); exact(g,h)
    if o.stateM.hasKey(0): exact(o.stateM[0],r.stateM[0])
    if o.stateV.hasKey(0): exact(o.stateV[0],r.stateV[0])
    doAssert o.t == r.t

let serial = newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
let multi = newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
let autoSerial = newExecutionContext(threads=1,backend=backendAuto,deterministic=true)
let autoMulti = newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
for ctx in [serial,multi,autoSerial,autoMulti]:
  withContext(ctx):
    for (n,d,k) in [(12,5,1),(96,9,7),(2048,33,11)]:
      let x = values([n,d],42)
      let r1 = newRng(17); let r2 = newRng(17)
      let a = fitKMeans(x,k,5,r1)
      let b = referenceKMeans(x,k,5,r2)
      echo "kmeans ", n, " ", d, " ", k
      exact(a.centers,b.centers)
      doAssert a.inertia == b.inertia and a.nIter == b.nIter
      doAssert r1.nextU32() == r2.nextU32()
    let untouched = values([12,5],23)
    let rr1 = newRng(5); let rr2 = newRng(5)
    let ki = fitKMeans(untouched,1,0,rr1)
    let kr = referenceKMeans(untouched,1,0,rr2)
    exact(ki.centers,kr.centers)
    doAssert ki.nIter == 0 and ki.inertia == 0
    doAssert rr1.nextU32() == rr2.nextU32()
    let repeated = zeros([2048,33])
    let r1 = newRng(21); let r2 = newRng(21)
    let ka = fitKMeans(repeated,8,4,r1)
    let kb = referenceKMeans(repeated,8,4,r2)
    exact(ka.centers,kb.centers)
    doAssert ka.inertia == kb.inertia and ka.nIter == kb.nIter
    doAssert r1.nextU32() == r2.nextU32()
    let x = values([1024,11],11)
    let q = values([48,11],12)
    let y = values([1024],13)
    for j in 0..<y.numel: y.basePtr[j] = Scalar(j mod 5-2)
    for k in [1,3,16,256,257,1024]:
      let m = fitKNN(x,y,k)
      for classify in [true,false]:
        exact(knnPredict(m,q,classify),referenceKnn(m,q,classify))
    # Every distance ties: stable train-index selection, and smallest class
    # wins when votes tie. Non-finite distances retain the old sort.
    let ties = zeros([32,3])
    let tq = zeros([64,3])
    let labels = values([32],17)
    for i in 0..<32: labels.basePtr[i] = Scalar(i mod 4-2)
    for nanCase in [false,true]:
      if nanCase: ties.basePtr[9] = Scalar(NaN)
      let m = fitKNN(ties,labels,4)
      for classify in [true,false]:
        when compileOption("nanChecks"):
          if nanCase:
            # Debug execution intentionally traps IEEE NaN arithmetic;
            # verify the candidate and the historical full sort both reject.
            var candidateRejected = false
            var referenceRejected = false
            try: discard knnPredict(m,tq,classify)
            except FloatInvalidOpDefect: candidateRejected = true
            try: discard referenceKnn(m,tq,classify)
            except FloatInvalidOpDefect: referenceRejected = true
            doAssert candidateRejected and referenceRejected
          else:
            exact(knnPredict(m,tq,classify),referenceKnn(m,tq,classify))
        else:
          exact(knnPredict(m,tq,classify),referenceKnn(m,tq,classify))
    convHelpers(1,3,8,7,3,2,2,1,1,2)
    convHelpers(1,32,31,37,3,5,1,2,1,2)
    convHelpers(5,16,23,31,3,2,1,1,2,1)
    for kind in OptKind:
      echo "opt ", kind
      optTest(kind,129)
      optTest(kind,131077)
      optTest(kind,131077,true)
    # Reject invalid later state before any earlier weight/timestep mutation.
    let o = adam()
    let p0 = values([5],17); let p1 = values([7],19)
    let before = values([5],17)
    o.warmState([p0,p1])
    o.stateV[1] = zeros([1])
    var caught = false
    try: o.fusedStep([p0,p1],[ones([5]),ones([7])])
    except ValueError: caught = true
    doAssert caught and o.t == 0
    exact(p0,before)
    o.stateV.del(1)
    caught = false
    try: o.step([p0,p1],[ones([5]),ones([7])])
    except ValueError: caught = true
    doAssert caught and o.t == 0
    exact(p0,before)

# Same weights/inputs/accumulation across independent training budgets.
let a = conv2d(16,33,3,3,pH=1,pW=1,kernel=ckIm2col)
let b = conv2d(16,33,3,3,pH=1,pW=1,kernel=ckIm2col)
b.W.copyInto(a.W); b.b.copyInto(a.b)
let x = values([2,16,24,24],22)
let gy = values([2,33,24,24],25)
var ay,by,ag,bg: Tensor
for i in 0..<2:
  withContext(serial):
    ay = forward(a,x); ag = backward(a,gy)
  withContext(multi):
    by = forward(b,x); bg = backward(b,gy)
  echo "conv train"
  exact(ay,by); exact(ag,bg)
  exact(a.grads[0],b.grads[0]); exact(a.grads[1],b.grads[1])
# Legacy callers may supply overlapping views for weight and bias gradients.
# The historical all-weight-then-all-bias update must remain sequential.
let wa = values([a.W.numel],41)
let wb = values([b.W.numel],41)
a.grads[0] = wa.reshape(a.W.shape); a.grads[1] = wa.slice(0,0,a.outC)
b.grads[0] = wb.reshape(b.W.shape); b.grads[1] = wb.slice(0,0,b.outC)
doAssert sameBuffer(a.grads[0],a.grads[1]) and sameBuffer(b.grads[0],b.grads[1])
withContext(serial):
  discard forward(a,x); ag = backward(a,gy)
withContext(multi):
  discard forward(b,x); bg = backward(b,gy)
exact(wa,wb); exact(ag,bg)
shutdown(serial); shutdown(multi); shutdown(autoSerial); shutdown(autoMulti)
echo "general_training_cpu OK"
