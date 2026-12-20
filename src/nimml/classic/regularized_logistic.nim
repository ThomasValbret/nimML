## Binary logistic / multinomial softmax with L1/L2 elastic-net penalties.
## FISTA with monotone restart and smooth-loss backtracking; FP64 parameters.
import std/[math,algorithm,sets]
import ../core/[alloc,tensor]
import ../data/class_labels
import ../parallel/pool
import ../ops/sparse
import ./linear_weights
import ./persist_codec

const
  DefaultLogisticWork* = 500_000_000
  DefaultLogisticBytes* = 128*1024*1024
  MaxLogisticParameters = 1_000_000
  MaxLogisticClasses = 4096
  MaxF32 = 3.4028234663852886e38

type RegularizedLogistic* = object
  classList:seq[int]
  anchors,offsets,parameters:seq[float64] # rows: class, [features..., bias]
  alpha,ratio,tolerance,objective,kkt:float64
  fitIntercept:bool
  iterations:int

proc require(ok:bool;message:string) =
  if not ok: raise newException(ValueError,message)
proc checkParams(alpha,ratio,tolerance:float64;iterations:int) =
  require(finiteNumber(alpha) and alpha>0 and finiteNumber(ratio) and ratio>=0 and ratio<=1 and
    finiteNumber(tolerance) and tolerance>0 and tolerance<1 and iterations>0,"invalid regularized logistic parameters")
proc checkBudget(work,bytes:float64;maxWork,maxBytes:int) =
  require(maxWork>=0 and maxBytes>=0 and work<=float64(maxWork) and bytes<=float64(maxBytes),
    "regularized logistic budget exceeded")
proc heads(c:int):int = (if c==2: 1 else: c)
proc validSize(d,c:int) =
  require(d>0 and d<MaxLogisticParameters and c>=2 and c<=MaxLogisticClasses and
    d+1<=MaxLogisticParameters div heads(c),"regularized logistic parameter limit exceeded")
proc regularizedLogisticWidth*(m:RegularizedLogistic):int = m.anchors.len
proc regularizedLogisticClasses*(m:RegularizedLogistic):seq[int] = m.classList
proc regularizedLogisticIterations*(m:RegularizedLogistic):int = m.iterations
proc regularizedLogisticObjective*(m:RegularizedLogistic):float64 = m.objective
proc regularizedLogisticKkt*(m:RegularizedLogistic):float64 = m.kkt
proc regularizedLogisticConverged*(m:RegularizedLogistic):bool =
  m.iterations>0 and m.kkt<=m.tolerance
proc regularizedLogisticAlpha*(m:RegularizedLogistic):float64 = m.alpha
proc regularizedLogisticL1Ratio*(m:RegularizedLogistic):float64 = m.ratio
proc regularizedLogisticCoefficients*(m:RegularizedLogistic):TensorOf[float64] =
  let d=m.regularizedLogisticWidth; let k=heads(m.classList.len)
  validSize(d,m.classList.len)
  result=emptyOf[float64]([k,d])
  for g in 0..<k:
    for j in 0..<d: result.basePtr[g*d+j]=m.parameters[g*(d+1)+j]
proc regularizedLogisticIntercepts*(m:RegularizedLogistic):seq[float64] =
  let d=m.regularizedLogisticWidth; let k=heads(m.classList.len)
  validSize(d,m.classList.len)
  result=newSeq[float64](k)
  for g in 0..<k:
    var b=m.parameters[g*(d+1)+d]
    for j in 0..<d: b-=m.parameters[g*(d+1)+j]*(m.anchors[j]+m.offsets[j])
    require(finiteNumber(b),"nonfinite regularized logistic intercept")
    result[g]=b
proc regularizedLogisticFeatureScores*(m:RegularizedLogistic):seq[float64] =
  ## Maximum absolute coefficient across heads, in original feature units.
  let d=m.regularizedLogisticWidth; let k=heads(m.classList.len)
  validSize(d,m.classList.len)
  result=newSeq[float64](d)
  for j in 0..<d:
    for g in 0..<k: result[j]=max(result[j],abs(m.parameters[g*(d+1)+j]))
proc regularizedLogisticSelectedFeatures*(m:RegularizedLogistic;minAbsCoefficient=0.0):seq[int] =
  require(finiteNumber(minAbsCoefficient) and minAbsCoefficient>=0,"invalid logistic coefficient threshold")
  for j,v in m.regularizedLogisticFeatureScores:
    if v>minAbsCoefficient: result.add(j)

proc sigmoid(s:float64):float64 {.inline.} =
  if s>=0: 1/(1+exp(-s))
  else:
    let e=exp(s)
    e/(1+e)
proc shrink(v,t:float64):float64 {.inline.} =
  if v>t: v-t
  elif v< -t: v+t
  else: 0

proc logits(x:TensorOf[float64];p:seq[float64];k:int):TensorOf[float64] =
  let n=x.shape[0]; let d=x.shape[1]; let a=x.basePtr
  let w=cast[ptr UncheckedArray[float64]](unsafeAddr p[0])
  result=emptyOf[float64]([n,k]); let s=result.basePtr
  parallelForWork(n,float64(n)*float64(d)*float64(k),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for g in 0..<k:
        var v=w[g*(d+1)+d]
        for j in 0..<d: v+=a[i*d+j]*w[g*(d+1)+j]
        s[i*k+g]=v)
  for i in 0..<result.numel: require(finiteNumber(s[i]),"nonfinite regularized logistic score")

proc lossResidual(scores:TensorOf[float64];labels:seq[int];mass:seq[float64];k:int):
    tuple[value:float64,residual:TensorOf[float64]] =
  let n=scores.shape[0]; let nf=float64(n); let s=scores.basePtr
  result.residual=emptyOf[float64]([n,k]); let r=result.residual.basePtr
  var losses=newSeq[float64](n)
  let l=cast[ptr UncheckedArray[float64]](addr losses[0])
  let y=cast[ptr UncheckedArray[int]](unsafeAddr labels[0])
  parallelForWork(n,float64(n)*float64(k),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      if k==1:
        let z=s[i]
        let signed=if y[i]==1: -z else: z
        l[i]=max(0.0,signed)+ln(1+exp(-abs(signed)))
        r[i]=if y[i]==1: -sigmoid(-z) else: sigmoid(z)
      else:
        var peak=s[i*k]
        for g in 1..<k: peak=max(peak,s[i*k+g])
        var total=0.0
        for g in 0..<k:
          r[i*k+g]=exp(s[i*k+g]-peak)
          total+=r[i*k+g]
        l[i]=(peak-s[i*k+y[i]])+ln(total)
        for g in 0..<k: r[i*k+g]=r[i*k+g]/total-(if y[i]==g: 1.0 else: 0.0))
  for i,v in losses: result.value+=(if mass.len==0: v/nf else: v*mass[i])

proc evaluate(a:TensorOf[float64];labels:seq[int];p:seq[float64];k:int;l2:float64;
              fitIntercept,gradient:bool;mass:seq[float64]):tuple[value:float64,grad:seq[float64]] =
  let n=a.shape[0]; let d=a.shape[1]; let nf=float64(n)
  let loss=lossResidual(logits(a,p,k),labels,mass,k)
  let residual=loss.residual; let r=residual.basePtr
  result.value=loss.value
  let mw=if mass.len==0: nil else: cast[ptr UncheckedArray[float64]](unsafeAddr mass[0])
  template weighted(v:float64;i:int):float64 = (if mw==nil: v/nf else: v*mw[i])
  for i,v in p:
    if i mod (d+1)!=d and l2>0: result.value+=0.5*l2*v*v
  require(finiteNumber(result.value) and result.value>=0,"nonfinite regularized logistic objective")
  if gradient:
    result.grad=newSeq[float64](p.len)
    let g=cast[ptr UncheckedArray[float64]](addr result.grad[0])
    let w=cast[ptr UncheckedArray[float64]](unsafeAddr p[0]); let x=a.basePtr
    parallelForWork(p.len,float64(n)*float64(k)*float64(d+1),proc(lo,hi:int) {.gcsafe.} =
      for j in lo..<hi:
        let col=j mod (d+1); let h=j div (d+1)
        var v=0.0
        if col==d:
          if fitIntercept:
            for i in 0..<n: v+=weighted(r[i*k+h],i)
        else:
          for i in 0..<n: v+=weighted(x[i*d+col]*r[i*k+h],i)
          v+=l2*w[j]
        g[j]=v)
    for v in result.grad: require(finiteNumber(v),"nonfinite regularized logistic gradient")

proc penalty(p:seq[float64];d:int;l1:float64):float64 =
  if l1>0:
    for i,v in p:
      if i mod (d+1)!=d: result+=l1*abs(v)
  require(finiteNumber(result),"nonfinite logistic penalty")
proc violation(p,g:seq[float64];d:int;l1:float64):float64 =
  for j,w in p:
    let v=if j mod (d+1)==d: abs(g[j])
          elif w>0: abs(g[j]+l1)
          elif w<0: abs(g[j]-l1)
          else: max(0.0,abs(g[j])-l1)
    result=max(result,v)
  require(finiteNumber(result),"nonfinite regularized logistic KKT")

proc centered(x:Tensor;anchors,offsets:seq[float64]):TensorOf[float64] =
  let a=x.contiguous; let n=a.shape[0]; let d=a.shape[1]; let p=a.basePtr
  for i in 0..<a.numel: require(finiteNumber(float64(p[i])),"nonfinite regularized logistic feature")
  result=emptyOf[float64]([n,d]); let q=result.basePtr
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr anchors[0])
  let po=cast[ptr UncheckedArray[float64]](unsafeAddr offsets[0])
  parallelForWork(n,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<d: q[i*d+j]=float64(p[i*d+j])-pa[j]-po[j])

proc optimize(m:var RegularizedLogistic;trace,setupWork,evalWork,memory:float64;
              maxIterations,maxWork,maxBytes:int;
              evaluate:proc(p:seq[float64];grad:bool):tuple[value:float64,grad:seq[float64]]) =
  let d=m.regularizedLogisticWidth; let k=heads(m.classList.len); let pcount=m.parameters.len
  let l1=m.alpha*m.ratio; let l2=m.alpha*(1-m.ratio); let fitIntercept=m.fitIntercept
  var used=setupWork
  template eval(vec:seq[float64];grad:bool):untyped =
    block:
      checkBudget(used+evalWork,memory,maxWork,maxBytes)
      used+=evalWork
      evaluate(vec,grad)
  var current=eval(m.parameters,true)
  var objective=current.value+penalty(m.parameters,d,l1)
  var old=m.parameters
  var momentum=1.0
  var step=1/max(1e-300,(if k==1: 0.25 else: 0.5)*trace+l2)
  for it in 0..<maxIterations:
    m.iterations=it+1
    m.kkt=violation(m.parameters,current.grad,d,l1)
    m.objective=objective
    if m.regularizedLogisticConverged: return
    var nextMomentum=(1+sqrt(1+4*momentum*momentum))/2
    var v=m.parameters
    for j in 0..<pcount: v[j]+=(momentum-1)/nextMomentum*(m.parameters[j]-old[j])
    var center=if momentum==1: current else: eval(v,true)
    step=min(step*1.25,1e100)
    var candidate=newSeq[float64](pcount)
    var probe:tuple[value:float64,grad:seq[float64]]
    var newObj=0.0
    var accepted=false
    for trial in 0..<160:
      var dot=0.0; var dist=0.0
      for j in 0..<pcount:
        let raw=v[j]-step*center.grad[j]
        candidate[j]=if j mod (d+1)==d: (if fitIntercept: raw else: 0.0) else: shrink(raw,step*l1)
        let delta=candidate[j]-v[j]
        dot+=center.grad[j]*delta; dist+=delta*delta
      # Non-finite candidate is an invalid line-search trial, not model state.
      if finiteNumber(dot) and finiteNumber(dist):
        probe=eval(candidate,false)
        newObj=probe.value+penalty(candidate,d,l1)
        let bound=center.value+dot+0.5*dist/step
        let slack=1e-15*max(1.0,center.value)
        if probe.value<=bound+slack:
          if newObj<=objective+1e-15*max(1.0,objective):
            accepted=true; break
          # Monotone restart from last accepted iterate.
          v=m.parameters; center=current; nextMomentum=1
      step*=0.5
      require(step>0,"regularized logistic step underflow")
    require(accepted,"regularized logistic line search exhausted")
    old=m.parameters; m.parameters=candidate; momentum=nextMomentum
    current=eval(m.parameters,true); objective=current.value+penalty(m.parameters,d,l1)
  m.objective=objective
  m.kkt=violation(m.parameters,current.grad,d,l1)

proc fitDenseLogistic(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                              maxIterations=2000;tolerance=1e-7;maxWork=DefaultLogisticWork;
                              maxBytes=DefaultLogisticBytes):RegularizedLogistic =
  checkParams(alpha,l1Ratio,tolerance,maxIterations)
  require(x!=nil and x.shape.len==2 and x.shape[0]>0 and x.shape[1]>0 and
    y!=nil and y.shape.len in [1,2] and y.shape[0]==x.shape[0] and
    (y.shape.len==1 or y.shape[1]==1),"invalid regularized logistic data")
  let n=x.shape[0]; let d=x.shape[1]; let nf=float64(n); let df=float64(d); let nd=nf*df
  checkBudget(5*nd+20*nf,12*nd+(if sampleWeight==nil: 32.0 else: 44.0)*nf,maxWork,maxBytes)
  let mass=if sampleWeight==nil: @[] else: sampleMass(sampleWeight,n)
  let yy=y.contiguous; var ids=initHashSet[int]()
  var labels=newSeq[int](n)
  for i in 0..<n:
    labels[i]=checkedClassId(float64(yy.basePtr[i]))
    if labels[i] notin ids:
      require(ids.len<MaxLogisticClasses,"too many logistic classes")
      ids.incl(labels[i])
  for id in ids: result.classList.add(id)
  result.classList.sort()
  let c=result.classList.len; validSize(d,c); checkIds(result.classList,2)
  let k=heads(c); let kf=float64(k); let pcount=k*(d+1); let pf=float64(pcount)
  var used=5*nd+24*nf
  let evalWork=8*nd*kf+20*nf*kf+20*pf
  let memory=12*nd+32*nf*kf+(if sampleWeight==nil: 32.0 else: 44.0)*nf+128*pf+32*df
  checkBudget(used+evalWork,memory,maxWork,maxBytes)
  var counts=newSeq[int](c); var classMass=newSeq[float64](c)
  for i in 0..<n:
    labels[i]=result.classList.lowerBound(labels[i])
    inc counts[labels[i]]
    if mass.len>0: classMass[labels[i]]+=mass[i]
  if mass.len>0:
    for v in classMass: require(v>0,"class has zero sample mass")
  result.alpha=alpha; result.ratio=l1Ratio; result.tolerance=tolerance; result.fitIntercept=fitIntercept
  result.anchors=newSeq[float64](d); result.offsets=newSeq[float64](d)
  if fitIntercept:
    let t=x.contiguous; let p=t.basePtr
    for j in 0..<d:
      var first=0
      if mass.len>0:
        while mass[first]==0: inc first
      result.anchors[j]=float64(p[first*d+j])
      for i in 0..<n:
        let v=float64(p[i*d+j])-result.anchors[j]
        result.offsets[j]+=(if mass.len==0: v/nf else: mass[i]*v)
  let a=centered(x,result.anchors,result.offsets)
  result.parameters=newSeq[float64](pcount)
  if fitIntercept:
    if k==1: result.parameters[d]=ln(if mass.len==0: float64(counts[1])/float64(counts[0]) else: classMass[1]/classMass[0])
    else:
      var center=0.0
      for g in 0..<k: center+=ln(if mass.len==0: float64(counts[g])/nf else: classMass[g])/kf
      for g in 0..<k: result.parameters[g*(d+1)+d]=ln(if mass.len==0: float64(counts[g])/nf else: classMass[g])-center
  let l2=alpha*(1-l1Ratio)
  var trace=if fitIntercept: 1.0 else: 0.0
  for i in 0..<a.numel:
    trace+=(if mass.len==0: a.basePtr[i]*a.basePtr[i]/nf else: mass[i div d]*a.basePtr[i]*a.basePtr[i])
  result.optimize(trace,used,evalWork,memory,maxIterations,maxWork,maxBytes,
    proc(p:seq[float64];grad:bool):tuple[value:float64,grad:seq[float64]] =
      evaluate(a,labels,p,k,l2,fitIntercept,grad,mass))

proc sparseLogits(x:CsrMatrix;p,anchors,offsets:seq[float64];k:int;training:bool):TensorOf[float64] =
  let n=x.rows; let d=x.cols
  var active:seq[int]
  if not training:
    for j in 0..<d:
      if anchors[j]!=0: active.add(j)
  var bases=newSeq[float64](k)
  for g in 0..<k:
    bases[g]=p[g*(d+1)+d]
    for j in 0..<d: bases[g]-=offsets[j]*p[g*(d+1)+j]
  result=emptyOf[float64]([n,k]); let q=result.basePtr
  parallelForWork(n,float64(k)*(float64(x.nnz)+float64(n)*(1+float64(active.len))),
    proc(lo,hi:int) {.gcsafe.} =
      for i in lo..<hi:
        for g in 0..<k:
          let off=g*(d+1)
          var v=bases[g]; var a=0
          for at in x.rowStart(i)..<x.rowEnd(i):
            let j=x.columnAt(at)
            while a<active.len and active[a]<j:
              let col=active[a]; v-=anchors[col]*p[off+col]; inc a
            if a<active.len and active[a]==j: inc a
            v+=(float64(x.valueAt(at))-anchors[j])*p[off+j]
          while a<active.len:
            let col=active[a]; v-=anchors[col]*p[off+col]; inc a
          q[i*k+g]=v)
  for i in 0..<result.numel: require(finiteNumber(q[i]),"nonfinite sparse logistic score")

proc evaluateSparse(x,columns:CsrMatrix;anchors,offsets,mass:seq[float64];labels:seq[int];
                    p:seq[float64];k:int;l2:float64;fitIntercept,gradient:bool):
    tuple[value:float64,grad:seq[float64]] =
  let n=x.rows; let d=x.cols
  let loss=lossResidual(sparseLogits(x,p,anchors,offsets,k,true),labels,mass,k)
  let residual=loss.residual; let r=residual.basePtr
  result.value=loss.value
  for i,v in p:
    if i mod (d+1)!=d and l2>0: result.value+=0.5*l2*v*v
  require(finiteNumber(result.value) and result.value>=0,"nonfinite sparse logistic objective")
  if gradient:
    var sums=newSeq[float64](k)
    for i in 0..<n:
      for g in 0..<k:
        r[i*k+g]*=mass[i]; sums[g]+=r[i*k+g]
    result.grad=newSeq[float64](p.len)
    let outp=cast[ptr UncheckedArray[float64]](addr result.grad[0])
    parallelForWork(p.len,float64(k)*(float64(x.nnz)+float64(d+1)),proc(lo,hi:int) {.gcsafe.} =
      for j in lo..<hi:
        let col=j mod (d+1); let h=j div (d+1)
        if col==d:
          outp[j]=if fitIntercept: sums[h] else: 0.0
        else:
          var v= -offsets[col]*sums[h]
          for at in columns.rowStart(col)..<columns.rowEnd(col):
            let i=columns.columnAt(at)
            v+=(float64(columns.valueAt(at))-anchors[col])*r[i*k+h]
          outp[j]=v+l2*p[j])
    for v in result.grad: require(finiteNumber(v),"nonfinite sparse logistic gradient")

proc fitRegularizedLogistic*(x:CsrMatrix;y:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                              maxIterations=2000;tolerance=1e-7;maxWork=DefaultLogisticWork;
                              maxBytes=DefaultLogisticBytes;sampleWeight:Tensor=nil):RegularizedLogistic =
  checkParams(alpha,l1Ratio,tolerance,maxIterations)
  require(x!=nil and x.rows>0 and x.cols>0 and y!=nil and y.shape.len in [1,2] and
    y.shape[0]==x.rows and (y.shape.len==1 or y.shape[1]==1),"invalid sparse logistic data")
  let n=x.rows; let d=x.cols; let nf=float64(n); let df=float64(d); let nz=float64(x.nnz)
  require(n<=high(int) div 2,"sparse sample count exceeds limit")
  require(d<MaxLogisticParameters,"regularized logistic parameter limit exceeded")
  let setup=12*nz+32*nf+12*df+gapWork(n,x.nnz,d)
  checkBudget(setup,16*nz+60*nf+64*df,maxWork,maxBytes)
  let mass=sampleMass(sampleWeight,n)
  let yy=y.contiguous; var ids=initHashSet[int]()
  var labels=newSeq[int](n)
  for i in 0..<n:
    labels[i]=checkedClassId(float64(yy.basePtr[i]))
    if labels[i] notin ids:
      require(ids.len<MaxLogisticClasses,"too many logistic classes")
      ids.incl(labels[i])
  for id in ids: result.classList.add(id)
  result.classList.sort()
  let c=result.classList.len; validSize(d,c); checkIds(result.classList,2)
  let k=heads(c); let kf=float64(k); let pcount=k*(d+1); let pf=float64(pcount)
  let evalWork=12*nz*kf+24*nf*kf+24*pf
  let memory=16*nz+32*nf*kf+60*nf+128*pf+64*df
  checkBudget(setup+evalWork,memory,maxWork,maxBytes)
  var counts=newSeq[float64](c)
  for i in 0..<n:
    labels[i]=result.classList.lowerBound(labels[i])
    counts[labels[i]]+=mass[i]
  for v in counts: require(v>0,"class has zero sample mass")
  result.alpha=alpha; result.ratio=l1Ratio; result.tolerance=tolerance; result.fitIntercept=fitIntercept
  let columns=transposeCSR(x)
  let stats=sparseCenters(columns,mass,fitIntercept)
  result.anchors=stats.anchors; result.offsets=stats.offsets
  result.parameters=newSeq[float64](pcount)
  if fitIntercept:
    if k==1: result.parameters[d]=ln(counts[1]/counts[0])
    else:
      var center=0.0
      for g in 0..<k: center+=ln(counts[g])/kf
      for g in 0..<k: result.parameters[g*(d+1)+d]=ln(counts[g])-center
  var trace=if fitIntercept: 1.0 else: 0.0
  for v in stats.norms: trace+=v
  let l2=alpha*(1-l1Ratio)
  result.optimize(trace,setup,evalWork,memory,maxIterations,maxWork,maxBytes,
    proc(p:seq[float64];grad:bool):tuple[value:float64,grad:seq[float64]] =
      evaluateSparse(x,columns,stats.anchors,stats.offsets,mass,labels,p,k,l2,fitIntercept,grad))

proc fitL1Logistic*(x:CsrMatrix;y:Tensor;alpha=0.1;fitIntercept=true;maxIterations=2000;
                    tolerance=1e-7;maxWork=DefaultLogisticWork;maxBytes=DefaultLogisticBytes;
                    sampleWeight:Tensor=nil):RegularizedLogistic =
  fitRegularizedLogistic(x,y,alpha,1.0,fitIntercept,maxIterations,tolerance,maxWork,maxBytes,sampleWeight)

proc fitRegularizedLogistic*(x,y:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                              maxIterations=2000;tolerance=1e-7;maxWork=DefaultLogisticWork;
                              maxBytes=DefaultLogisticBytes):RegularizedLogistic =
  fitDenseLogistic(x,y,nil,alpha,l1Ratio,fitIntercept,maxIterations,tolerance,maxWork,maxBytes)

proc fitRegularizedLogistic*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;fitIntercept=true;
                              maxIterations=2000;tolerance=1e-7;maxWork=DefaultLogisticWork;
                              maxBytes=DefaultLogisticBytes):RegularizedLogistic =
  fitDenseLogistic(x,y,sampleWeight,alpha,l1Ratio,fitIntercept,maxIterations,tolerance,maxWork,maxBytes)

proc fitL1Logistic*(x,y:Tensor;alpha=0.1;fitIntercept=true;maxIterations=2000;
                    tolerance=1e-7;maxWork=DefaultLogisticWork;
                    maxBytes=DefaultLogisticBytes):RegularizedLogistic =
  fitRegularizedLogistic(x,y,alpha,1.0,fitIntercept,maxIterations,tolerance,maxWork,maxBytes)

proc fitL1Logistic*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;fitIntercept=true;maxIterations=2000;
                    tolerance=1e-7;maxWork=DefaultLogisticWork;
                    maxBytes=DefaultLogisticBytes):RegularizedLogistic =
  fitRegularizedLogistic(x,y,sampleWeight,alpha,1.0,fitIntercept,maxIterations,tolerance,maxWork,maxBytes)

proc logisticOutput(m:RegularizedLogistic;s:TensorOf[float64];proba:bool):Tensor =
  let n=s.shape[0]; let k=s.shape[1]; let c=m.classList.len; let nf=float64(n); let p=s.basePtr
  result=empty([n,if proba: c else: 1]); let q=result.basePtr
  let ids=cast[ptr UncheckedArray[int]](unsafeAddr m.classList[0])
  parallelForWork(n,nf*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      if k==1:
        if proba:
          q[i*2]=Scalar(sigmoid(-p[i])); q[i*2+1]=Scalar(sigmoid(p[i]))
        else: q[i]=Scalar(ids[if p[i]>0: 1 else: 0])
      else:
        var best=0
        for g in 1..<k:
          if p[i*k+g]>p[i*k+best]: best=g
        if proba:
          var sum=0.0
          for g in 0..<k: sum+=exp(p[i*k+g]-p[i*k+best])
          for g in 0..<k: q[i*k+g]=Scalar(exp(p[i*k+g]-p[i*k+best])/sum)
        else: q[i]=Scalar(ids[best]))

proc regularizedLogisticQuery(m:RegularizedLogistic;x:Tensor;proba:bool;maxWork,maxBytes:int):Tensor =
  let d=m.regularizedLogisticWidth; let c=m.classList.len; validSize(d,c)
  require(x!=nil and x.shape.len==2 and x.shape[1]==d,"invalid regularized logistic query")
  let n=x.shape[0]; let nf=float64(n); let nd=nf*float64(d); let k=heads(c)
  checkBudget(3*nd+4*nd*float64(k)+12*nf*float64(c),12*nd+12*nf*float64(c),maxWork,maxBytes)
  let a=centered(x,m.anchors,m.offsets); let s=logits(a,m.parameters,k)
  logisticOutput(m,s,proba)
proc predictRegularizedLogistic*(m:RegularizedLogistic;x:Tensor;maxWork=DefaultLogisticWork;
                                  maxBytes=DefaultLogisticBytes):Tensor =
  regularizedLogisticQuery(m,x,false,maxWork,maxBytes)
proc predictRegularizedLogisticProba*(m:RegularizedLogistic;x:Tensor;maxWork=DefaultLogisticWork;
                                       maxBytes=DefaultLogisticBytes):Tensor =
  regularizedLogisticQuery(m,x,true,maxWork,maxBytes)

proc regularizedLogisticQuery(m:RegularizedLogistic;x:CsrMatrix;proba:bool;maxWork,maxBytes:int):Tensor =
  let d=m.regularizedLogisticWidth; let c=m.classList.len; validSize(d,c)
  require(x!=nil and x.cols==d,"invalid sparse logistic query")
  let nf=float64(x.rows); let k=heads(c); let kf=float64(k)
  var count=0
  for a in m.anchors:
    if a!=0: inc count
  checkBudget(4*kf*(float64(x.nnz)+nf*float64(count)+float64(d))+12*nf*float64(c),
    8*float64(count)+12*nf*float64(c)+8*kf,maxWork,maxBytes)
  logisticOutput(m,sparseLogits(x,m.parameters,m.anchors,m.offsets,k,false),proba)

proc predictRegularizedLogistic*(m:RegularizedLogistic;x:CsrMatrix;maxWork=DefaultLogisticWork;
                                  maxBytes=DefaultLogisticBytes):Tensor =
  regularizedLogisticQuery(m,x,false,maxWork,maxBytes)
proc predictRegularizedLogisticProba*(m:RegularizedLogistic;x:CsrMatrix;maxWork=DefaultLogisticWork;
                                       maxBytes=DefaultLogisticBytes):Tensor =
  regularizedLogisticQuery(m,x,true,maxWork,maxBytes)

proc checkState(m:RegularizedLogistic) =
  let d=m.regularizedLogisticWidth; let c=m.classList.len
  validSize(d,c); checkIds(m.classList,2)
  checkParams(m.alpha,m.ratio,m.tolerance,m.iterations)
  codecCheck(m.offsets.len==d and m.parameters.len==heads(c)*(d+1),"invalid logistic model shape")
  codecCheck(finiteNumber(m.objective) and m.objective>=0 and finiteNumber(m.kkt) and m.kkt>=0,"invalid logistic diagnostics")
  for j in 0..<d:
    codecCheck(finiteNumber(m.anchors[j]) and abs(m.anchors[j])<=MaxF32 and
      finiteNumber(m.offsets[j]) and abs(m.offsets[j])<=2*MaxF32,"invalid logistic center")
    if not m.fitIntercept: codecCheck(m.anchors[j]==0 and m.offsets[j]==0,"invalid no-intercept center")
  for j,v in m.parameters:
    codecCheck(finiteNumber(v),"nonfinite logistic parameter")
    if not m.fitIntercept and j mod (d+1)==d: codecCheck(v==0,"invalid no-intercept bias")
proc encodeClassicPayload*(w:var ClassicWriter;m:RegularizedLogistic) =
  m.checkState()
  w.putIds(m.classList,2); w.putSeq64(m.anchors); w.putSeq64(m.offsets); w.putSeq64(m.parameters)
  w.putF64(m.alpha); w.putF64(m.ratio); w.putF64(m.tolerance); w.putBool(m.fitIntercept)
  w.putInt(m.iterations); w.putF64(m.objective); w.putF64(m.kkt)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[RegularizedLogistic]):RegularizedLogistic =
  result.classList=r.getIds(2); result.anchors=r.getSeq64(); result.offsets=r.getSeq64(); result.parameters=r.getSeq64()
  result.alpha=r.getF64(); result.ratio=r.getF64(); result.tolerance=r.getF64(); result.fitIntercept=r.getBool()
  result.iterations=r.getInt(); result.objective=r.getF64(); result.kkt=r.getF64()
  result.checkState()
