## Dense FP64 cyclic coordinate descent for Lasso / Elastic Net.
## Objective: ||y-Xw-b||²/(2N) + alpha*r*||w||1 + alpha*(1-r)*||w||²/2.
import std/math
import ../core/[alloc,tensor]
import ../parallel/pool
import ../ops/sparse
import ./linear_weights
import ./persist_codec

const
  DefaultRegularizedWork* = 500_000_000
  DefaultRegularizedBytes* = 128*1024*1024
  MaxRegularizedWidth = 1_000_000
  MaxF32 = 3.4028234663852886e38

type RegularizedRegression* = object
  weights,anchors,offsets:seq[float64]
  targetAnchor,targetOffset:float64
  alpha,ratio,tolerance:float64
  intercept:bool
  sweeps:int
  objective,kkt,relativeKkt:float64

proc require(ok:bool;message:string) =
  if not ok: raise newException(ValueError,message)

proc checkParams(alpha,ratio,tol:float64;maxSweeps:int) =
  require(finiteNumber(alpha) and alpha>0 and finiteNumber(ratio) and ratio>=0 and ratio<=1 and
    finiteNumber(tol) and tol>0 and tol<1 and maxSweeps>0,"invalid Elastic Net parameters")

proc regularizedWidth*(m:RegularizedRegression):int = m.weights.len
proc regularizedCoefficients*(m:RegularizedRegression):seq[float64] = m.weights
proc regularizedSweeps*(m:RegularizedRegression):int = m.sweeps
proc regularizedObjective*(m:RegularizedRegression):float64 = m.objective
proc regularizedKktViolation*(m:RegularizedRegression):float64 = m.kkt
proc regularizedRelativeKkt*(m:RegularizedRegression):float64 = m.relativeKkt
proc regularizedConverged*(m:RegularizedRegression):bool =
  m.weights.len>0 and m.sweeps>0 and m.relativeKkt<=m.tolerance
proc regularizedAlpha*(m:RegularizedRegression):float64 = m.alpha
proc regularizedL1Ratio*(m:RegularizedRegression):float64 = m.ratio

proc regularizedSelectedFeatures*(m:RegularizedRegression;minAbsCoefficient=0.0):seq[int] =
  require(m.regularizedWidth>0 and finiteNumber(minAbsCoefficient) and minAbsCoefficient>=0,
    "invalid regularized model or coefficient threshold")
  for i,w in m.weights:
    if abs(w)>minAbsCoefficient: result.add(i)

proc regularizedIntercept*(m:RegularizedRegression):float64 =
  require(m.regularizedWidth>0,"uninitialized regularized model")
  var dot=0.0
  for j,w in m.weights: dot+=w*(m.anchors[j]+m.offsets[j])
  result=m.targetAnchor+(m.targetOffset-dot)
  require(finiteNumber(result),"nonfinite regularized intercept")

proc shrink(v,lambda:float64):float64 {.inline.} =
  if v>lambda: v-lambda
  elif v< -lambda: v+lambda
  else: 0.0

proc fitDenseElasticNet(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                    maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                    maxBytes=DefaultRegularizedBytes):RegularizedRegression =
  ## One deterministic cyclic sweep updates all coefficients in feature order.
  ## On maxSweeps, return an explicitly nonconverged model. Budget exhaustion
  ## raises rather than silently publishing a partially qualified solution.
  checkParams(alpha,l1Ratio,tolerance,maxSweeps)
  require(x!=nil and x.shape.len==2 and x.shape[0]>0 and x.shape[1]>0 and
    x.shape[1]<=MaxRegularizedWidth and y!=nil and y.shape.len in [1,2] and
    y.shape[0]==x.shape[0] and (y.shape.len==1 or y.shape[1]==1),"invalid Elastic Net data")
  let n=x.shape[0]; let d=x.shape[1]; let nf=float64(n); let df=float64(d)
  let nd=nf*df
  # FP64 feature-major matrix, potential F32 contiguous copies, target,
  # residual and per-feature statistics. Bounds are temporary allocations,
  # not RSS. Charge a conservative number of scalar loop iterations.
  require(maxBytes>=0 and 12*nd+(if sampleWeight==nil: 20.0 else: 32.0)*nf+80*df<=float64(maxBytes),
    "Elastic Net memory budget exceeded")
  let setupWork=5*nd+5*nf+4*df
  let sweepWork=5*nd+4*nf+8*df
  require(maxWork>=0 and setupWork+sweepWork<=float64(maxWork),
    "Elastic Net work budget exceeded")
  let mass=if sampleWeight==nil: @[] else: sampleMass(sampleWeight,n)
  let mw=if mass.len==0: nil else: cast[ptr UncheckedArray[float64]](unsafeAddr mass[0])
  template weighted(v:float64;i:int):float64 = (if mw==nil: v/nf else: v*mw[i])
  let a=x.contiguous; let b=y.contiguous
  let p=a.basePtr; let py=b.basePtr
  for i in 0..<a.numel: require(finiteNumber(float64(p[i])),"nonfinite Elastic Net feature")
  for i in 0..<n: require(finiteNumber(float64(py[i])),"nonfinite Elastic Net target")

  result.intercept=fitIntercept; result.alpha=alpha; result.ratio=l1Ratio; result.tolerance=tolerance
  result.weights=newSeq[float64](d); result.anchors=newSeq[float64](d)
  result.offsets=newSeq[float64](d)
  if fitIntercept:
    var first=0
    if mw!=nil:
      while mw[first]==0: inc first
    result.targetAnchor=float64(py[first])
    for i in 0..<n: result.targetOffset+=weighted(float64(py[i])-result.targetAnchor,i)
  let ya=result.targetAnchor; let yo=result.targetOffset
  let target=emptyOf[float64]([n]); let residual=emptyOf[float64]([n])
  let pt=target.basePtr; let pr=residual.basePtr
  var yy=0.0
  for i in 0..<n:
    pt[i]=float64(py[i])-ya-yo; pr[i]=pt[i]
    yy+=weighted(pt[i]*pt[i],i)
  var anchorRow=0
  if mw!=nil:
    while mw[anchorRow]==0: inc anchorRow
  let firstRow=anchorRow
  let columns=emptyOf[float64]([d,n]); let pc=columns.basePtr
  let pa=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  var norms=newSeq[float64](d)
  let pn=cast[ptr UncheckedArray[float64]](addr norms[0])
  parallelForWork(d,nd*3,proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      if fitIntercept:
        pa[j]=float64(p[firstRow*d+j])
        for i in 0..<n: pm[j]+=weighted(float64(p[i*d+j])-pa[j],i)
      var norm=0.0
      for i in 0..<n:
        let v=float64(p[i*d+j])-pa[j]-pm[j]
        pc[j*n+i]=v
        norm+=weighted(v*v,i)
      pn[j]=norm)
  let l1=alpha*l1Ratio; let l2=alpha*(1-l1Ratio)
  for j in 0..<d: require(finiteNumber(norms[j]+l2),"nonfinite Elastic Net curvature")
  let pw=cast[ptr UncheckedArray[float64]](addr result.weights[0])
  var violations=newSeq[float64](d); var relative=newSeq[float64](d)
  let pv=cast[ptr UncheckedArray[float64]](addr violations[0])
  let pk=cast[ptr UncheckedArray[float64]](addr relative[0])
  var used=setupWork
  for sweep in 0..<maxSweeps:
    require(sweepWork<=float64(maxWork)-used,"Elastic Net work budget exceeded before convergence")
    used+=sweepWork
    for j in 0..<d:
      if norms[j]==0: continue
      var corr=0.0
      for i in 0..<n: corr+=weighted(pc[j*n+i]*pr[i],i)
      let old=pw[j]
      let next=shrink(corr+norms[j]*old,l1)/(norms[j]+l2)
      require(finiteNumber(next),"nonfinite Elastic Net update")
      let delta=next-old
      if delta!=0:
        pw[j]=next
        for i in 0..<n: pr[i]-=pc[j*n+i]*delta
    # Refresh residuals in original coefficient order to limit accumulated
    # subtraction drift; disjoint sample rows are independent.
    parallelForWork(n,nd,proc(lo,hi:int) {.gcsafe.} =
      for i in lo..<hi:
        var err=pt[i]
        for j in 0..<d: err-=pc[j*n+i]*pw[j]
        pr[i]=err)
    # KKT condition: grad + lambda1*sign(w)=0, or |grad|<=lambda1
    # at zero. Relative violation is scaled per column by the Cauchy bound
    # on the initial correlation plus regularization; no raw-unit cutoff.
    parallelForWork(d,nd,proc(lo,hi:int) {.gcsafe.} =
      for j in lo..<hi:
        var corr=0.0
        for i in 0..<n: corr+=weighted(pc[j*n+i]*pr[i],i)
        let g=l2*pw[j]-corr
        let v=if pw[j]>0: abs(g+l1)
              elif pw[j]<0: abs(g-l1)
              else: max(0.0,abs(g)-l1)
        let scale=max(1e-300,max(l1,max(sqrt(norms[j])*sqrt(yy),abs(l2*pw[j]))))
        pv[j]=v; pk[j]=v/scale)
    result.kkt=0; result.relativeKkt=0
    for j in 0..<d:
      require(finiteNumber(pv[j]) and finiteNumber(pk[j]),"nonfinite Elastic Net KKT residual")
      result.kkt=max(result.kkt,pv[j]); result.relativeKkt=max(result.relativeKkt,pk[j])
    result.sweeps=sweep+1
    if result.regularizedConverged: break
  var obj=0.0
  for i in 0..<n: obj+=0.5*(weighted(pr[i]*pr[i],i))
  for j in 0..<d:
    if l1>0: obj+=l1*abs(pw[j])
    if l2>0: obj+=0.5*l2*pw[j]*pw[j]
  require(finiteNumber(obj) and obj>=0,"nonfinite Elastic Net objective")
  result.objective=obj

proc fitElasticNet*(x,y:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                    maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                    maxBytes=DefaultRegularizedBytes):RegularizedRegression =
  fitDenseElasticNet(x,y,nil,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance,maxWork,maxBytes)

proc fitElasticNet*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                    maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                    maxBytes=DefaultRegularizedBytes):RegularizedRegression =
  fitDenseElasticNet(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxSweeps,tolerance,maxWork,maxBytes)

proc fitLasso*(x,y:Tensor;alpha=0.1;fitIntercept=true;maxSweeps=1000;
                tolerance=1e-7;maxWork=DefaultRegularizedWork;
                maxBytes=DefaultRegularizedBytes):RegularizedRegression =
  fitElasticNet(x,y,alpha,1.0,fitIntercept,maxSweeps,tolerance,maxWork,maxBytes)

proc fitLasso*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;fitIntercept=true;
                maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                maxBytes=DefaultRegularizedBytes):RegularizedRegression =
  fitElasticNet(x,y,sampleWeight,alpha,1.0,fitIntercept,maxSweeps,tolerance,maxWork,maxBytes)

proc fitElasticNet*(x:CsrMatrix;y:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                    maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                    maxBytes=DefaultRegularizedBytes;sampleWeight:Tensor=nil):RegularizedRegression =
  ## Weighted sparse coordinate descent. CSR rows + CSR transpose, not a dense
  ## centered matrix. Residuals have a shared scalar shift for implicit zeros.
  checkParams(alpha,l1Ratio,tolerance,maxSweeps)
  require(x!=nil and x.rows>0 and x.cols>0 and x.cols<=MaxRegularizedWidth and
    y!=nil and y.shape.len in [1,2] and y.shape[0]==x.rows and
    (y.shape.len==1 or y.shape[1]==1),"invalid sparse Elastic Net data")
  let n=x.rows; let d=x.cols; let nf=float64(n); let df=float64(d); let nz=float64(x.nnz)
  require(n<=high(int) div 2,"sparse sample count exceeds limit")
  let setup=12*nz+12*nf+12*df+gapWork(n,x.nnz,d)
  let sweepWork=14*nz+12*nf+20*df
  require(maxBytes>=0 and 16*nz+48*nf+128*df<=float64(maxBytes),"sparse Elastic Net memory budget exceeded")
  require(maxWork>=0 and setup+sweepWork<=float64(maxWork),"sparse Elastic Net work budget exceeded")
  let mass=sampleMass(sampleWeight,n)
  let columns=transposeCSR(x)
  let stats=sparseCenters(columns,mass,fitIntercept)
  result.anchors=stats.anchors; result.offsets=stats.offsets
  result.weights=newSeq[float64](d)
  result.alpha=alpha; result.ratio=l1Ratio; result.tolerance=tolerance; result.intercept=fitIntercept
  let yy=y.contiguous
  for i in 0..<n: require(finiteNumber(float64(yy.basePtr[i])),"nonfinite Elastic Net target")
  if fitIntercept:
    var first=0
    while mass[first]==0: inc first
    result.targetAnchor=float64(yy.basePtr[first])
    for i in 0..<n: result.targetOffset+=mass[i]*(float64(yy.basePtr[i])-result.targetAnchor)
  let ya=result.targetAnchor; let yo=result.targetOffset
  var target=newSeq[float64](n); var residual=newSeq[float64](n)
  var targetNorm=0.0
  for i in 0..<n:
    target[i]=float64(yy.basePtr[i])-ya-yo
    residual[i]=target[i]
    targetNorm+=mass[i]*target[i]*target[i]
  let l1=alpha*l1Ratio; let l2=alpha*(1-l1Ratio)
  let pw=cast[ptr UncheckedArray[float64]](addr result.weights[0])
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr stats.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr stats.offsets[0])
  let pr=cast[ptr UncheckedArray[float64]](addr residual[0])
  let pt=cast[ptr UncheckedArray[float64]](unsafeAddr target[0])
  let mw=cast[ptr UncheckedArray[float64]](unsafeAddr mass[0])
  let pn=cast[ptr UncheckedArray[float64]](unsafeAddr stats.norms[0])
  var relative=newSeq[float64](d); var violations=newSeq[float64](d)
  let pv=cast[ptr UncheckedArray[float64]](addr violations[0])
  let pk=cast[ptr UncheckedArray[float64]](addr relative[0])
  var used=setup
  var massSum=0.0
  for v in mass: massSum+=v
  for sweep in 0..<maxSweeps:
    require(sweepWork<=float64(maxWork)-used,"sparse Elastic Net work budget exceeded")
    used+=sweepWork
    var shift=0.0; var sum=0.0
    for i in 0..<n: sum+=mw[i]*pr[i]
    for j in 0..<d:
      if pn[j]==0: continue
      var corr= -pm[j]*sum
      for at in columns.rowStart(j)..<columns.rowEnd(j):
        let i=columns.columnAt(at); let v=float64(columns.valueAt(at))-pa[j]
        corr+=mw[i]*v*(pr[i]+shift)
      let old=pw[j]
      let next=shrink(corr+pn[j]*old,l1)/(pn[j]+l2)
      require(finiteNumber(next),"nonfinite sparse Elastic Net update")
      let delta=next-old
      if delta!=0:
        pw[j]=next
        for at in columns.rowStart(j)..<columns.rowEnd(j):
          let i=columns.columnAt(at)
          let diff=delta*(float64(columns.valueAt(at))-pa[j])
          pr[i]-=diff
          sum-=mw[i]*diff
        shift+=delta*pm[j]
        sum+=delta*pm[j]*massSum
    # Refresh the residual using sparse rows and fixed feature order.
    var offset=0.0
    for j in 0..<d: offset+=pm[j]*pw[j]
    let base=offset
    parallelForWork(n,nz+nf,proc(lo,hi:int) {.gcsafe.} =
      for i in lo..<hi:
        var err=pt[i]+base
        for at in x.rowStart(i)..<x.rowEnd(i):
          let j=x.columnAt(at)
          err-=(float64(x.valueAt(at))-pa[j])*pw[j]
        pr[i]=err)
    var residualMean=0.0
    for i in 0..<n: residualMean+=mw[i]*pr[i]
    let mean=residualMean
    parallelForWork(d,nz+df,proc(lo,hi:int) {.gcsafe.} =
      for j in lo..<hi:
        var corr= -pm[j]*mean
        for at in columns.rowStart(j)..<columns.rowEnd(j):
          let i=columns.columnAt(at)
          corr+=mw[i]*(float64(columns.valueAt(at))-pa[j])*pr[i]
        let g=l2*pw[j]-corr
        let v=if pw[j]>0: abs(g+l1)
              elif pw[j]<0: abs(g-l1)
              else: max(0.0,abs(g)-l1)
        let scale=max(1e-300,max(l1,max(sqrt(pn[j])*sqrt(targetNorm),abs(l2*pw[j]))))
        pv[j]=v; pk[j]=v/scale)
    result.kkt=0; result.relativeKkt=0
    for j in 0..<d:
      require(finiteNumber(pv[j]) and finiteNumber(pk[j]),"nonfinite sparse Elastic Net KKT residual")
      result.kkt=max(result.kkt,pv[j]); result.relativeKkt=max(result.relativeKkt,pk[j])
    result.sweeps=sweep+1
    if result.regularizedConverged: break
  for i in 0..<n: result.objective+=0.5*mass[i]*pr[i]*pr[i]
  for j in 0..<d: result.objective+=l1*abs(pw[j])+0.5*l2*pw[j]*pw[j]
  require(finiteNumber(result.objective) and result.objective>=0,"nonfinite sparse Elastic Net objective")

proc fitLasso*(x:CsrMatrix;y:Tensor;alpha=0.1;fitIntercept=true;maxSweeps=1000;
                tolerance=1e-7;maxWork=DefaultRegularizedWork;maxBytes=DefaultRegularizedBytes;
                sampleWeight:Tensor=nil):RegularizedRegression =
  fitElasticNet(x,y,alpha,1.0,fitIntercept,maxSweeps,tolerance,maxWork,maxBytes,sampleWeight)

proc regularizedPredict*(m:RegularizedRegression;x:Tensor;maxWork=DefaultRegularizedWork;
                         maxBytes=DefaultRegularizedBytes):Tensor =
  let d=m.regularizedWidth
  require(d>0 and x!=nil and x.shape.len==2 and x.shape[1]==d,"invalid regularized query")
  let n=x.shape[0]; let nd=float64(n)*float64(d)
  require(maxWork>=0 and maxBytes>=0 and 2*nd<=float64(maxWork) and
    4*nd+8*float64(n)<=float64(maxBytes),"regularized query budget exceeded")
  let a=x.contiguous; let p=a.basePtr
  for i in 0..<a.numel: require(finiteNumber(float64(p[i])),"nonfinite regularized query")
  result=empty([n,1])
  let q=result.basePtr
  # Capture raw pointers only; holding m and result keeps buffers alive.
  let pw=cast[ptr UncheckedArray[float64]](unsafeAddr m.weights[0])
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr m.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr m.offsets[0])
  let ya=m.targetAnchor; let yo=m.targetOffset
  parallelForWork(n,nd,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var v=yo
      for j in 0..<d: v+=(float64(p[i*d+j])-pa[j]-pm[j])*pw[j]
      v+=ya
      q[i]=if finiteNumber(v) and abs(v)<=MaxF32: Scalar(v) else: Scalar(NaN))
  for i in 0..<n: require(finiteNumber(float64(q[i])),"regularized prediction outside Float32 range")

proc regularizedPredict*(m:RegularizedRegression;x:CsrMatrix;maxWork=DefaultRegularizedWork;
                         maxBytes=DefaultRegularizedBytes):Tensor =
  let d=m.regularizedWidth
  require(d>0 and x!=nil and x.cols==d,"invalid sparse regularized query")
  let n=x.rows; let nf=float64(n); let nz=float64(x.nnz)
  var count=0
  for a in m.anchors:
    if a!=0: inc count
  require(maxWork>=0 and maxBytes>=0 and 2*nz+2*nf*float64(count)+float64(d)+nf<=float64(maxWork) and
    8*nf+8*float64(count)<=float64(maxBytes),"sparse regularized query budget exceeded")
  # Track nonzero anchors explicitly: implicit zero at query time must
  # subtract its training center even for a column dense during training.
  var active:seq[int]
  var offset=m.targetOffset
  for j in 0..<d:
    if m.anchors[j]!=0: active.add(j)
    offset-=m.offsets[j]*m.weights[j]
  let base=offset; let ya=m.targetAnchor
  result=empty([n,1]); let q=result.basePtr
  parallelForWork(n,nz+nf*float64(count),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var v=base; var a=0
      for at in x.rowStart(i)..<x.rowEnd(i):
        let j=x.columnAt(at)
        while a<active.len and active[a]<j:
          let k=active[a]; v-=m.anchors[k]*m.weights[k]; inc a
        if a<active.len and active[a]==j: inc a
        v+=(float64(x.valueAt(at))-m.anchors[j])*m.weights[j]
      while a<active.len:
        let k=active[a]; v-=m.anchors[k]*m.weights[k]; inc a
      v+=ya
      q[i]=if finiteNumber(v) and abs(v)<=MaxF32: Scalar(v) else: Scalar(NaN))
  for i in 0..<n: require(finiteNumber(float64(q[i])),"regularized prediction outside Float32 range")

proc checkState(m:RegularizedRegression) =
  let d=m.regularizedWidth
  codecCheck(d>0 and d<=MaxRegularizedWidth and m.anchors.len==d and m.offsets.len==d,
    "invalid regularized model shape")
  checkParams(m.alpha,m.ratio,m.tolerance,m.sweeps)
  codecCheck(finiteNumber(m.targetAnchor) and abs(m.targetAnchor)<=MaxF32 and
    finiteNumber(m.targetOffset) and abs(m.targetOffset)<=2*MaxF32 and
    finiteNumber(m.objective) and m.objective>=0 and finiteNumber(m.kkt) and m.kkt>=0 and
    finiteNumber(m.relativeKkt) and m.relativeKkt>=0,"invalid regularized diagnostics")
  if not m.intercept:
    codecCheck(m.targetAnchor==0 and m.targetOffset==0,"invalid no-intercept target")
  for j in 0..<d:
    codecCheck(finiteNumber(m.weights[j]) and finiteNumber(m.anchors[j]) and abs(m.anchors[j])<=MaxF32 and
      finiteNumber(m.offsets[j]) and abs(m.offsets[j])<=2*MaxF32,"invalid regularized coefficient or center")
    if not m.intercept: codecCheck(m.anchors[j]==0 and m.offsets[j]==0,"invalid no-intercept center")

proc encodeClassicPayload*(w:var ClassicWriter;m:RegularizedRegression) =
  m.checkState()
  w.putSeq64(m.weights); w.putSeq64(m.anchors); w.putSeq64(m.offsets)
  w.putF64(m.targetAnchor); w.putF64(m.targetOffset)
  w.putF64(m.alpha); w.putF64(m.ratio); w.putF64(m.tolerance)
  w.putBool(m.intercept); w.putInt(m.sweeps)
  w.putF64(m.objective); w.putF64(m.kkt); w.putF64(m.relativeKkt)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[RegularizedRegression]):RegularizedRegression =
  result.weights=r.getSeq64(); result.anchors=r.getSeq64(); result.offsets=r.getSeq64()
  result.targetAnchor=r.getF64(); result.targetOffset=r.getF64()
  result.alpha=r.getF64(); result.ratio=r.getF64(); result.tolerance=r.getF64()
  result.intercept=r.getBool(); result.sweeps=r.getInt()
  result.objective=r.getF64(); result.kkt=r.getF64(); result.relativeKkt=r.getF64()
  result.checkState()
