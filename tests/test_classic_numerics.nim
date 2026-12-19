## Direct reconstruction, analytic LS/PCA oracles, and old bootstrap/RNG parity.
import std/[math]
import nimml

proc values(shape:openArray[int]; seed: uint64): Tensor =
  result=empty(shape)
  let r=newRng(seed)
  for i in 0..<result.numel: result.basePtr[i]=r.nextF32()-0.5'f32

proc data(shape:openArray[int]; vals:openArray[float32]): Tensor =
  result=empty(shape)
  doAssert vals.len==result.numel
  for i,v in vals: result.basePtr[i]=v
proc close(a,b:Tensor; tol=2e-5; absTol=0.0) =
  doAssert a.shape==b.shape
  let a=a.contiguous; let b=b.contiguous
  for i in 0..<a.numel:
    let x=float64(a.basePtr[i]); let y=float64(b.basePtr[i])
    doAssert abs(x-y)<=absTol+tol*max(max(abs(x),abs(y)),1e-30),
      "at " & $i & " " & $x & " vs " & $y
proc exact(a,b:Tensor) =
  doAssert a.shape==b.shape
  for i in 0..<a.numel:
    doAssert cast[uint32](a.basePtr[i])==cast[uint32](b.basePtr[i])

proc mult(a,b:Tensor): Tensor =
  result=zeros([a.shape[0],b.shape[1]])
  matmul(result,a,b)
proc trans(a:Tensor):Tensor =
  result=empty([a.shape[1],a.shape[0]])
  transpose2D(result,a)
proc ortho(a:Tensor) =
  let gram=mult(trans(a),a)
  close(gram,eye(a.shape[1]),tol=3e-5,absTol=3e-5)
proc reconstruction(a:Tensor) =
  echo "QR ", a.shape
  let qr=qrThin(a)
  ortho(qr.q)
  close(mult(qr.q,qr.r),a,tol=4e-5,absTol=2e-6)
  echo "SVD ", a.shape
  let sv=svdThin(a)
  ortho(sv.u); ortho(trans(sv.vt))
  let diag=zeros([sv.s.numel,sv.s.numel])
  for i in 0..<sv.s.numel:
    doAssert sv.s.basePtr[i]>=0
    if i>0: doAssert sv.s.basePtr[i-1]>=sv.s.basePtr[i]
    diag.basePtr[i*sv.s.numel+i]=sv.s.basePtr[i]
  close(mult(mult(sv.u,diag),sv.vt),a,tol=4e-5,absTol=2e-6)

proc compareNodes(a,b:Node) =
  doAssert a.leaf==b.leaf and a.feat==b.feat and
           a.thr==b.thr and a.value==b.value
  if not a.leaf:
    compareNodes(a.left,b.left); compareNodes(a.right,b.right)

proc oldBootstrap(X,y:Tensor; kind:TreeKind; nt:int; r:Rng):RandomForest =
  # Historical sampling/copy order oracle, training using serial feature search.
  result.kind=kind
  let n=X.shape[0]; let d=X.shape[1]
  let nf=max(1,int(sqrt(float64(d))))
  for t in 0..<nt:
    var ix=newSeq[int](n)
    for i in 0..<n: ix[i]=r.choice(n)
    let xx=empty(X.shape); let yy=empty(y.shape)
    for i in 0..<n:
      for j in 0..<d: xx.basePtr[i*d+j]=X.basePtr[ix[i]*d+j]
      yy.basePtr[i]=y.basePtr[ix[i]]
    result.trees.add(fitDecisionTree(xx,yy,kind,6,2,nf,newRng(r.nextU32())))

proc oldForestPredict(rf:RandomForest,X:Tensor):Tensor =
  var outputs:seq[Tensor]
  for t in rf.trees: outputs.add(predictTree(t,X))
  result=zeros([X.shape[0],1])
  for i in 0..<X.shape[0]:
    if rf.kind==tkRegress:
      var s=0.0
      for outp in outputs: s+=float64(outp.basePtr[i])
      result.basePtr[i]=Scalar(s/float64(outputs.len))
    else:
      var labels:seq[int]
      var counts:seq[int]
      for outp in outputs:
        let label=int(outp.basePtr[i])
        if label notin labels: labels.add(label); counts.add(1)
        else: inc counts[labels.find(label)]
      var best=0
      for j in 1..<counts.len:
        if counts[j]>counts[best]: best=j
      result.basePtr[i]=Scalar(labels[best])

let mono=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
let multi=newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
let auto=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)

for ctx in [mono,multi,auto]:
  withContext(ctx):
    for (m,n) in [(0,3),(3,0),(1,5),(5,1),(9,4),(4,9),(7,7),(256,24)]:
      reconstruction(values([m,n],42))
    reconstruction(zeros([6,3]))
    reconstruction(data([4,3],[1'f32,1,0,2,2,0,3,3,0,4,4,0]))
    echo "noncontiguous"
    # Noncontiguous input.
    reconstruction(values([7,3],13).transpose)
    echo "solve"
    let a=data([2,2],[0'f32,2,1,3])
    let rhs=data([2,2],[4'f32,8,7,15])
    close(solve(a,rhs),data([2,2],[1'f32,3,2,4]))
    # A later pivot swaps already-computed L entries: all swaps must
    # precede forward substitution. Historical interleaving is incorrect.
    let laterPivot=data([3,3],[4'f32,1,1,1,0,1,2,4,0])
    let twoRhs=data([3,2],[9'f32,17,4,6,10,4])
    close(solve(laterPivot,twoRhs),data([3,2],[1'f32,4,2,-1,3,2]),absTol=1e-6)
    close(mult(laterPivot,inv(laterPivot)),eye(3),absTol=1e-6)
    let ar=data([3,2],[1'f32,1,2,2,3,3])
    close(leastSquares(ar,data([3],[2'f32,4,6])),data([2],[1'f32,1]))
    var rejected=false
    try: discard leastSquares(ar,data([3],[2'f32,4,6]),lsQR)
    except ValueError: rejected=true
    doAssert rejected
    let aw=data([2,3],[1'f32,0,1,0,1,1])
    close(leastSquares(aw,data([2],[1'f32,2])),data([3],[0'f32,1,1]),absTol=1e-6)
    echo "least squares"
    let fullA=values([64,8],32)
    let expected=values([8,3],34)
    let yy=mult(fullA,expected)
    close(leastSquares(fullA,yy),expected,tol=4e-5,absTol=2e-6)
    close(leastSquares(fullA,yy,lsSVD),expected,tol=4e-5,absTol=2e-6)
    echo "regression"
    # Condition number near 10^4: normal equations lose the low direction.
    let x=empty([128,2]); let y=empty([128,1])
    for i in 0..<128:
      let z=Scalar(i mod 16-8)/8'f32
      let noise=Scalar(i div 16 mod 2*2-1)/4096'f32
      x.basePtr[i*2]=z
      x.basePtr[i*2+1]=z+noise
      y.basePtr[i]=3'f32*z-2'f32*(z+noise)+0.125'f32
    let lr=fitLinearRegression(x,y)
    close(lr.w,data([3,1],[3'f32,-2,0.125]),tol=4e-4)
    close(predictLinearRegression(lr,x),y,tol=2e-5,absTol=2e-6)
    let simple=fitLinearRegression(data([2,1],[-1'f32,1]),data([2,1],[1'f32,5]),2)
    close(simple.w,data([2,1],[1'f32,3]),tol=3e-6)
    echo "eigh PCA"
    # Scaling by 10^±30 must not erase the eigensystem.
    for scale in [1e-30'f32,1'f32,1e30'f32]:
      let e=data([2,2],[2'f32*scale,scale,scale,2'f32*scale])
      var ev,vec:Tensor
      eigh(e,ev,vec)
      ortho(vec)
      let d=zeros([2,2])
      d.basePtr[0]=ev.basePtr[0]; d.basePtr[3]=ev.basePtr[1]
      close(mult(mult(vec,d),trans(vec)),e,tol=3e-5)
      let pp=data([4,2],[2'f32*scale,scale,2'f32*scale,-scale,-2'f32*scale,scale,-2'f32*scale,-scale])
      for solver in [pcaCovariance,pcaSVD]:
        let p=fitPCA(pp,2,solver)
        doAssert abs(p.explained[0]-0.8)<1e-5 and abs(p.explained[1]-0.2)<1e-5
        doAssert abs(p.totalVar/(float64(scale)*float64(scale))-20.0/3.0)<1e-4
        close(pcaInverse(p,pcaTransform(p,pp)),pp,tol=5e-5)
    let offset=data([2,1],[100000000'f32,100000008'f32])
    let po=fitPCA(offset,1)
    let projected=pcaTransform(po,offset)
    doAssert abs(projected.basePtr[0]+projected.basePtr[1])<1e-5
    doAssert abs(abs(projected.basePtr[0])-4)<1e-5
    close(pcaInverse(po,projected),offset,tol=0)
    let wide=values([5,12],53)
    let p=fitPCA(wide,5)
    close(pcaInverse(p,pcaTransform(p,wide)),wide,tol=3e-5,absTol=2e-6)
    let lg=fitLogisticRegression(data([4,1],[-100'f32,-90,90,100]),
      data([4,1],[0'f32,0,1,1]),epochs=10,lr=10'f32)
    for loss in lg.losses: doAssert classify(loss) notin {fcNan,fcInf,fcNegInf}
    doAssert lg.losses[^1]<=lg.losses[0]
echo "numeric reconstruction and analytic cases OK"

let x=values([1024,24],123)
let y=empty([1024,1]); let yr=values([1024,1],124)
# Repeated feature columns + tied feature values.
for i in 0..<1024:
  x.basePtr[i*24]=Scalar(i mod 8)
  x.basePtr[i*24+1]=x.basePtr[i*24]
  y.basePtr[i]=Scalar(i mod 3-1)
for kind in [tkClassify,tkRegress]:
  let label=if kind==tkClassify:y else:yr
  var old,actual:RandomForest
  var tree1,tree4:DecisionTree
  let r1=newRng(42); let r2=newRng(42)
  withContext(mono):
    old=oldBootstrap(x,label,kind,13,r1)
    tree1=fitDecisionTree(x,label,kind,6,rng=newRng(19))
  withContext(multi):
    actual=fitRandomForest(x,label,kind,13,6,rng=r2)
    tree4=fitDecisionTree(x,label,kind,6,rng=newRng(19))
    exact(predictForest(actual,x),oldForestPredict(old,x))
    exact(predictTree(tree4,x),predictTree(tree1,x))
  compareNodes(tree1.root,tree4.root)
  doAssert r1.nextU32()==r2.nextU32()
  for i in 0..<old.trees.len:
    compareNodes(old.trees[i].root,actual.trees[i].root)
    doAssert old.trees[i].rng.st==actual.trees[i].rng.st
shutdown(mono); shutdown(multi); shutdown(auto)
echo "forest structure, predictions and RNG parity OK"

# Global score is invariant to uneven minibatches (the historical per-batch
# average gives zero on singleton/constant target batches).
let yy=data([5,1],[0'f32,0,10,10,20])
let pp=data([5,1],[1'f32,1,9,9,18])
let metric:Metric=metricR2()
metric.update(pp.slice(0,0,2),yy.slice(0,0,2),2)
metric.update(pp.slice(0,2,5),yy.slice(0,2,5),3)
doAssert abs(float64(metric.result)-r2score(pp,yy))<1e-7
metric.reset()
doAssert metric.result==0
metric.update(yy,yy)
doAssert metric.result==1
doAssert r2score(yy.transpose,yy.transpose)==1
let logits=data([3,2],[5'f32,1,0,2,4,0])
let labels=data([3,1],[0'f32,1,1])
close(confusionMatrix(logits,labels,2),data([2,2],[1'f32,0,1,1]),tol=0)
var invalid=false
try: discard confusionMatrix(logits,data([3,1],[0'f32,2,1]),2)
except ValueError: invalid=true
doAssert invalid
let ds=tensorDataset(values([11,2],44),zeros([11,1]))
var held=newSeq[int](11)
var fold=0
for (train,test) in kFoldSplits(ds,4,newRng(781)):
  doAssert test.len==(if fold<3: 3 else: 2)
  doAssert train.len+test.len==11
  for i in test.indices:
    inc held[i]
    doAssert i notin train.indices
  inc fold
doAssert fold==4
for v in held: doAssert v==1
var folds:seq[seq[int]]
for (_,test) in kFoldSplits(ds,4,newRng(781)): folds.add(test.indices)
fold=0
for (_,test) in kFoldSplits(ds,4,newRng(781)):
  doAssert test.indices==folds[fold]
  inc fold
let offsets=data([2,2],[100000000'f32,100000000,100000008,100000000])
let ods=tensorDataset(offsets,zeros([2,1]))
let st=fitStandardize(ods)
close(applyStandardize(offsets,st),data([2,2],[-1'f32,0,1,0]),tol=0)
close(applyStandardize(offsets.transpose,st),applyStandardize(offsets.transpose.contiguous,st),tol=0)
close(applyMinMax(offsets,fitMinMax(ods)),data([2,2],[0'f32,0,1,0]),tol=0)
echo "global metrics, fold partition and preparation stability OK"
