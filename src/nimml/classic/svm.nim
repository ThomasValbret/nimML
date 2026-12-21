## L2-regularized squared-hinge SVM, binary or one-vs-rest.
## Intercept is regularized; biasScale=0 disables it.
import std/[math, algorithm, tables]
import ../core/[alloc,tensor]
import ../ops/sparse
import ../data/[class_labels,rng,sample_weights]
import ../parallel/pool
import ./persist_codec

type
  SVMDiagnostics* = object
    epochs*: int
    maxViolation*: float64
    converged*: bool
  LinearSVM* = ref object
    ids: seq[int]
    w,b: TensorOf[float64]
    width: int
    diagnostics: seq[SVMDiagnostics]
  KernelSVM* = ref object
    ids: seq[int]
    support: Tensor
    coef: TensorOf[float64]
    gamma,bias2: float64
    diagnostics: seq[SVMDiagnostics]

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc checked(v:float64):float64 {.inline.} =
  if not finite(v): raise newException(ValueError,"nonfinite SVM arithmetic")
  v
proc score32(v:float64):Scalar =
  if not finite(v) or abs(v)>3.4028234663852886e38:
    raise newException(ValueError,"SVM score outside Float32")
  let s=Scalar(v)
  if not finite(float64(s)): raise newException(ValueError,"SVM score outside Float32")
  s

proc input(x:Tensor;training:bool):Tensor =
  if x==nil or x.shape.len!=2 or x.shape[1]<=0 or (training and x.shape[0]<=0):
    raise newException(ValueError,"SVM requires a feature matrix")
  result=x.contiguous
  for i in 0..<result.numel:
    if not finite(float64(result.basePtr[i])): raise newException(ValueError,"nonfinite SVM features")
proc input(x:CsrMatrix;training:bool):CsrMatrix =
  if x==nil or x.cols<=0 or (training and x.rows<=0):
    raise newException(ValueError,"SVM requires a feature matrix")
  x
proc rows(x:Tensor):int = x.shape[0]
proc cols(x:Tensor):int = x.shape[1]
proc entries(x:Tensor):float64 = float64(x.numel)
proc entries(x:CsrMatrix):float64 = float64(x.nnz)+float64(x.rows)
iterator features(x:Tensor;r:int):tuple[j:int,v:float64] =
  for j in 0..<x.shape[1]: yield (j,float64(x.basePtr[r*x.shape[1]+j]))
iterator features(x:CsrMatrix;r:int):tuple[j:int,v:float64] =
  for i in x.rowStart(r)..<x.rowEnd(r): yield (x.columnAt(i),float64(x.valueAt(i)))

proc labels(y:Tensor;n:int):tuple[ids,index:seq[int]] =
  let raw=classIds(y)
  if raw.len!=n: raise newException(ValueError,"SVM label count mismatch")
  var map=initTable[int,int]()
  for v in raw:
    if v notin map:
      map[v]=0
      result.ids.add(v)
  result.ids.sort()
  if result.ids.len<2: raise newException(ValueError,"SVM needs at least two classes")
  for i,v in result.ids: map[v]=i
  for v in raw: result.index.add(map[v])

proc params(cost,tol,biasScale:float64;maxEpochs:int):tuple[ridge,bias2:float64] =
  if not finite(cost) or cost<=0 or not finite(tol) or tol<=0 or
     not finite(biasScale) or biasScale<0 or maxEpochs<=0:
    raise newException(ValueError,"invalid SVM configuration")
  result=(0.5/cost,biasScale*biasScale)
  if not finite(result.ridge) or result.ridge<=0 or not finite(result.bias2):
    raise newException(ValueError,"SVM configuration overflows")

proc weightedRidge(ridge:float64;w:float64):float64 =
  ## L2 squared hinge with per-observation cost C*w. Use division of
  ## the existing reciprocal cost, avoiding overflow in C*w.
  result=ridge/w
  if not finite(result) or result<=0:
    raise newException(ValueError,"weighted SVM cost outside representable dual range")

proc modelCount(n:int):int = (if n==2: 1 else: n)
proc signFor(index,k,nc:int):float64 {.inline.} =
  if index==(if nc==2: 1 else: k): 1.0 else: -1.0
proc violation(alpha,g:float64):float64 {.inline.} =
  if alpha>0: abs(g) else: max(0.0,-g)
proc classes*(m:LinearSVM):seq[int] =
  if m==nil: raise newException(ValueError,"unfitted SVM")
  for v in m.ids: result.add(v)
proc classes*(m:KernelSVM):seq[int] =
  if m==nil: raise newException(ValueError,"unfitted SVM")
  for v in m.ids: result.add(v)
proc svmDiagnostics*(m:LinearSVM):seq[SVMDiagnostics] =
  if m==nil: raise newException(ValueError,"unfitted SVM")
  for v in m.diagnostics: result.add(v)
proc svmDiagnostics*(m:KernelSVM):seq[SVMDiagnostics] =
  if m==nil: raise newException(ValueError,"unfitted SVM")
  for v in m.diagnostics: result.add(v)
proc supportCount*(m:KernelSVM):int =
  if m==nil: raise newException(ValueError,"unfitted SVM")
  m.support.shape[0]

proc fitLinear[T](raw:T;y:Tensor;cost:float64;maxEpochs:int;tol,biasScale:float64;rng:Rng;sampleWeight:Tensor=nil):LinearSVM =
  let x=input(raw,true)
  let n=rows(x); let d=cols(x)
  var lab:tuple[ids,index:seq[int]]
  var active:seq[int]
  let (ridge,bias2)=params(cost,tol,biasScale,maxEpochs)
  let weightedFit=sampleWeight!=nil
  var rowRidge:seq[float64]
  if not weightedFit:
    lab=labels(y,n)
  else:
    rowRidge=newSeq[float64](n)
    let weight=checkedSampleWeights(sampleWeight,n)
    let weighted=weightedClassRows(y,weight.values,n)
    lab=(weighted.ids,weighted.index)
    active=weighted.active
    if lab.ids.len<2: raise newException(ValueError,"weighted SVM needs two positive-mass classes")
    for i in active: rowRidge[i]=weightedRidge(ridge,weight.values[i])
  let nc=lab.ids.len; let nm=modelCount(nc)
  result=LinearSVM(ids:lab.ids,width:d,w:zerosOf[float64]([nm,d]),b:zerosOf[float64]([nm]))
  let diag=emptyOf[float64]([n])
  let selected=if weightedFit: active.len else: n
  for i in 0..<selected:
    let r=if weightedFit: active[i] else: i
    var q=(if weightedFit: rowRidge[r] else: ridge)+bias2
    for (_,v) in features(x,r): q+=v*v
    diag.basePtr[r]=checked(q)
  var order=newSeq[int](selected)
  for k in 0..<nm:
    let alpha=zerosOf[float64]([n]); let a=alpha.basePtr
    let w=offsetPtr(result.w.basePtr,k*d)
    var b=0.0
    var stat:SVMDiagnostics
    for i in 0..<selected: order[i]=if weightedFit: active[i] else: i
    for ep in 1..maxEpochs:
      if rng!=nil: shuffle(rng,order)
      for r in order:
        let s=signFor(lab.index[r],k,nc)
        var v=b
        for (j,f) in features(x,r): v+=w[j]*f
        let g=checked(s*v-1+a[r]*(if weightedFit: rowRidge[r] else: ridge))
        let next=checked(max(0.0,a[r]-g/diag.basePtr[r]))
        let delta=(next-a[r])*s
        a[r]=next
        if delta!=0:
          for (j,f) in features(x,r): w[j]=checked(w[j]+delta*f)
          b=checked(b+delta*bias2)
      stat=SVMDiagnostics(epochs:ep)
      for i in 0..<selected:
        let r=if weightedFit: active[i] else: i
        var v=b
        for (j,f) in features(x,r): v+=w[j]*f
        let g=checked(signFor(lab.index[r],k,nc)*v-1+a[r]*(if weightedFit: rowRidge[r] else: ridge))
        stat.maxViolation=max(stat.maxViolation,violation(a[r],g))
      stat.converged=stat.maxViolation<=tol
      if stat.converged: break
    result.b.basePtr[k]=b
    result.diagnostics.add(stat)

proc fitLinearSVM*(x:Tensor;y:Tensor;cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0;rng:Rng=nil):LinearSVM =
  fitLinear(x,y,cost,maxEpochs,tol,biasScale,rng)
proc fitLinearSVM*(x:CsrMatrix;y:Tensor;cost=1.0;maxEpochs=1000;tol=1e-4;biasScale=1.0;rng:Rng=nil):LinearSVM =
  fitLinear(x,y,cost,maxEpochs,tol,biasScale,rng)

proc fitLinearSVM*(x:Tensor;y:Tensor;sampleWeight:Tensor;cost=1.0;maxEpochs=1000;
    tol=1e-4;biasScale=1.0;rng:Rng=nil):LinearSVM =
  if sampleWeight==nil: raise newException(ValueError,"weighted SVM needs sample weights")
  fitLinear(x,y,cost,maxEpochs,tol,biasScale,rng,sampleWeight)
proc fitLinearSVM*(x:CsrMatrix;y:Tensor;sampleWeight:Tensor;cost=1.0;maxEpochs=1000;
    tol=1e-4;biasScale=1.0;rng:Rng=nil):LinearSVM =
  if sampleWeight==nil: raise newException(ValueError,"weighted SVM needs sample weights")
  fitLinear(x,y,cost,maxEpochs,tol,biasScale,rng,sampleWeight)

proc linearScores[T](m:LinearSVM;raw:T;predict:bool):Tensor =
  let x=input(raw,false)
  if m==nil or cols(x)!=m.width: raise newException(ValueError,"SVM feature mismatch")
  let d=m.width; let nc=m.ids.len; let nm=modelCount(nc)
  result=empty([rows(x),if predict: 1 else: nc])
  let p=result.basePtr; let w=m.w.basePtr; let b=m.b.basePtr
  parallelForWork(rows(x),entries(x)*float64(nm),
    proc(first,last:int) {.gcsafe.} =
      for r in first..<last:
        var best=0; var bestScore= -Inf
        for k in 0..<nm:
          var v=b[k]
          for (j,f) in features(x,r): v+=w[k*d+j]*f
          let s=score32(v)
          if nc==2:
            if predict: p[r]=Scalar(m.ids[if s>0: 1 else: 0])
            else: p[2*r]= -s; p[2*r+1]=s
          else:
            if s>bestScore: best=k; bestScore=s
            if not predict: p[r*nc+k]=s
        if predict and nc>2: p[r]=Scalar(m.ids[best]))

proc decisionLinearSVM*(m:LinearSVM;x:Tensor):Tensor = linearScores(m,x,false)
proc decisionLinearSVM*(m:LinearSVM;x:CsrMatrix):Tensor = linearScores(m,x,false)
proc predictLinearSVM*(m:LinearSVM;x:Tensor):Tensor = linearScores(m,x,true)
proc predictLinearSVM*(m:LinearSVM;x:CsrMatrix):Tensor = linearScores(m,x,true)

proc kernel(a,b:ptr UncheckedArray[Scalar];d:int;gamma,bias2:float64):float64 =
  var q=0.0
  for j in 0..<d:
    let diff=float64(a[j])-float64(b[j])
    q+=diff*diff
  bias2+(if q==0: 1.0 elif gamma>745.0/q: 0.0 else: exp(-gamma*q))

proc fitKernel(raw,y:Tensor;cost,gamma:float64;maxEpochs:int;tol,biasScale:float64;
    maxKernelBytes:int;rng:Rng;sampleWeight:Tensor):KernelSVM =
  ## Exact dense RBF Gram; reject before allocation if payload exceeds budget.
  var x=input(raw,true)
  let original=rows(x); let d=cols(x)
  let (ridge,bias2)=params(cost,tol,biasScale,maxEpochs)
  var lab:tuple[ids,index:seq[int]]
  var rowRidge:seq[float64]
  let weightedFit=sampleWeight!=nil
  if not weightedFit:
    lab=labels(y,original)
  else:
    let weight=checkedSampleWeights(sampleWeight,original)
    let weighted=weightedClassRows(y,weight.values,original)
    lab.ids=weighted.ids
    if lab.ids.len<2: raise newException(ValueError,"weighted SVM needs two positive-mass classes")
    let kept=weighted.active.len
    # Cap the Gram for positive-mass rows before allocating even the
    # compact input. All original rows were validated above.
    if maxKernelBytes<0 or kept>maxKernelBytes div sizeof(float64) div kept:
      raise newException(ValueError,"SVM Gram exceeds maxKernelBytes")
    let compact=empty([kept,d])
    for i,r in weighted.active:
      copyMem(offsetPtr(compact.basePtr,i*d),offsetPtr(x.basePtr,r*d),d*sizeof(Scalar))
      lab.index.add(weighted.index[r])
      rowRidge.add(weightedRidge(ridge,weight.values[r]))
    x=compact
  let n=rows(x); let nc=lab.ids.len; let nm=modelCount(nc)
  if not finite(gamma) or gamma<0: raise newException(ValueError,"invalid RBF gamma")
  let g=if gamma==0: 1.0/float64(d) else: gamma
  if maxKernelBytes<0 or n>maxKernelBytes div sizeof(float64) div n:
    raise newException(ValueError,"SVM Gram exceeds maxKernelBytes")
  let gram=emptyOf[float64]([n,n]); let p=gram.basePtr; let px=x.basePtr
  parallelForWork(n,float64(n)*float64(n)*float64(d),
    proc(first,last:int) {.gcsafe.} =
      for r in first..<last:
        for i in 0..<n: p[r*n+i]=kernel(offsetPtr(px,r*d),offsetPtr(px,i*d),d,g,bias2))
  result=KernelSVM(ids:lab.ids,gamma:g,bias2:bias2)
  let full=zerosOf[float64]([nm,n])
  var active=newSeq[bool](n)
  var order=newSeq[int](n)
  for k in 0..<nm:
    let a=offsetPtr(full.basePtr,k*n)
    let f=zerosOf[float64]([n]); let v=f.basePtr
    var stat:SVMDiagnostics
    for i in 0..<n: order[i]=i
    for ep in 1..maxEpochs:
      if rng!=nil: shuffle(rng,order)
      for r in order:
        let s=signFor(lab.index[r],k,nc)
        let grad=checked(s*v[r]-1+a[r]*(if weightedFit: rowRidge[r] else: ridge))
        let next=checked(max(0.0,a[r]-grad/checked(p[r*n+r]+(if weightedFit: rowRidge[r] else: ridge))))
        let delta=(next-a[r])*s
        a[r]=next
        if delta!=0:
          for i in 0..<n: v[i]=checked(v[i]+delta*p[r*n+i])
      stat=SVMDiagnostics(epochs:ep)
      for r in 0..<n:
        let grad=checked(signFor(lab.index[r],k,nc)*v[r]-1+a[r]*(if weightedFit: rowRidge[r] else: ridge))
        stat.maxViolation=max(stat.maxViolation,violation(a[r],grad))
      stat.converged=stat.maxViolation<=tol
      if stat.converged: break
    for i in 0..<n:
      if a[i]>0: active[i]=true
      a[i]*=signFor(lab.index[i],k,nc)
    result.diagnostics.add(stat)
  var ns=0
  for b in active:
    if b: inc ns
  result.support=empty([ns,d])
  result.coef=emptyOf[float64]([nm,ns])
  var q=0
  for i,b in active:
    if b:
      copyMem(offsetPtr(result.support.basePtr,q*d),offsetPtr(px,i*d),d*sizeof(Scalar))
      for k in 0..<nm: result.coef.basePtr[k*ns+q]=full.basePtr[k*n+i]
      inc q


proc fitKernelSVM*(raw,y:Tensor;cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;
    biasScale=1.0;maxKernelBytes=128*1024*1024;rng:Rng=nil):KernelSVM =
  fitKernel(raw,y,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng,nil)

proc fitKernelSVM*(raw,y:Tensor;sampleWeight:Tensor;cost=1.0;gamma=0.0;maxEpochs=1000;tol=1e-4;
    biasScale=1.0;maxKernelBytes=128*1024*1024;rng:Rng=nil):KernelSVM =
  if sampleWeight==nil: raise newException(ValueError,"weighted SVM needs sample weights")
  fitKernel(raw,y,cost,gamma,maxEpochs,tol,biasScale,maxKernelBytes,rng,sampleWeight)

proc kernelScores(m:KernelSVM;raw:Tensor;predict:bool):Tensor =
  let x=input(raw,false)
  if m==nil or cols(x)!=m.support.shape[1]: raise newException(ValueError,"SVM feature mismatch")
  let d=cols(x); let nc=m.ids.len; let nm=modelCount(nc); let ns=m.support.shape[0]
  result=empty([rows(x),if predict: 1 else: nc])
  let p=result.basePtr; let px=x.basePtr; let s=m.support.basePtr; let c=m.coef.basePtr
  parallelForWork(rows(x),float64(rows(x))*float64(ns)*(float64(d)+float64(nm)),
    proc(first,last:int) {.gcsafe.} =
      let scores=emptyOf[float64]([nm]); let v=scores.basePtr
      for r in first..<last:
        for k in 0..<nm: v[k]=0
        for i in 0..<ns:
          let h=kernel(offsetPtr(px,r*d),offsetPtr(s,i*d),d,m.gamma,m.bias2)
          for k in 0..<nm: v[k]+=c[k*ns+i]*h
        var best=0; var bestScore= -Inf
        for k in 0..<nm:
          let z=score32(v[k])
          if nc==2:
            if predict: p[r]=Scalar(m.ids[if z>0: 1 else: 0])
            else: p[2*r]= -z; p[2*r+1]=z
          else:
            if z>bestScore: best=k; bestScore=z
            if not predict: p[r*nc+k]=z
        if predict and nc>2: p[r]=Scalar(m.ids[best]))

proc decisionKernelSVM*(m:KernelSVM;x:Tensor):Tensor = kernelScores(m,x,false)
proc predictKernelSVM*(m:KernelSVM;x:Tensor):Tensor = kernelScores(m,x,true)

proc checkDiagnostics(ds:openArray[SVMDiagnostics];n:int) =
  codecCheck(ds.len==n,"invalid SVM diagnostic count")
  for d in ds:
    codecCheck(d.epochs>=1 and finiteNumber(d.maxViolation) and d.maxViolation>=0,"invalid SVM diagnostic")
proc putDiagnostics(w:var ClassicWriter;ds:seq[SVMDiagnostics]) =
  w.putCount(ds.len)
  for d in ds:
    w.putInt(d.epochs); w.putF64(d.maxViolation); w.putBool(d.converged)
proc getDiagnostics(r:var ClassicReader):seq[SVMDiagnostics] =
  let n=r.getCount(17)
  result=newSeq[SVMDiagnostics](n)
  for i in 0..<n:
    result[i]=SVMDiagnostics(epochs:r.getInt(),maxViolation:r.getF64(),converged:r.getBool())
proc classicWidth*(m:LinearSVM):int =
  codecCheck(m!=nil and m.width>0,"invalid linear SVM")
  checkIds(m.ids,2)
  let n=modelCount(m.ids.len)
  checkedShape(m.w,[n,m.width]); checkedShape(m.b,[n])
  checkDiagnostics(m.diagnostics,n)
  m.width
proc encodeClassicPayload*(w:var ClassicWriter;m:LinearSVM) =
  w.putInt(classicWidth(m)); w.putIds(m.ids,2)
  w.putTensor(m.w); w.putTensor(m.b); w.putDiagnostics(m.diagnostics)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[LinearSVM]):LinearSVM =
  result=LinearSVM(width:r.getInt(),ids:r.getIds(2))
  result.w=r.getTensor(float64); result.b=r.getTensor(float64)
  result.diagnostics=r.getDiagnostics()
  discard classicWidth(result)
proc classicWidth*(m:KernelSVM):int =
  codecCheck(m!=nil and finiteNumber(m.gamma) and m.gamma>0 and
    finiteNumber(m.bias2) and m.bias2>=0,"invalid kernel SVM")
  checkIds(m.ids,2); result=matrixWidth(m.support,true)
  let n=modelCount(m.ids.len)
  checkedShape(m.coef,[n,m.support.shape[0]])
  checkDiagnostics(m.diagnostics,n)
proc encodeClassicPayload*(w:var ClassicWriter;m:KernelSVM) =
  discard classicWidth(m)
  w.putIds(m.ids,2); w.putF64(m.gamma); w.putF64(m.bias2)
  w.putTensor(m.support); w.putTensor(m.coef); w.putDiagnostics(m.diagnostics)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[KernelSVM]):KernelSVM =
  result=KernelSVM(ids:r.getIds(2),gamma:r.getF64(),bias2:r.getF64())
  result.support=r.getTensor(float32); result.coef=r.getTensor(float64)
  result.diagnostics=r.getDiagnostics()
  discard classicWidth(result)
