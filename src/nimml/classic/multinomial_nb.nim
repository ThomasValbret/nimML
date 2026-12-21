## Multinomial Naive Bayes for nonnegative counts/features, dense or CSR.
import std/[math,tables,algorithm]
import ../core/[alloc,tensor]
import ../data/[class_labels,sample_weights]
import ../ops/sparse
import ../parallel/pool
import ./persist_codec

type MultinomialNB* = ref object
  classList:seq[int]
  logProb,logPrior:TensorOf[float64]
  width:int

proc classes*(m:MultinomialNB):seq[int] =
  if m==nil: raise newException(ValueError,"unfitted multinomial NB")
  # return a copy; callers cannot mutate the fitted estimator
  result=newSeq[int](m.classList.len)
  for i,c in m.classList: result[i]=c

proc fitMultinomialNB*(x:CsrMatrix;y:Tensor;alpha=1.0):MultinomialNB =
  if x==nil or x.rows<=0 or x.cols<=0 or
     classify(alpha) in {fcNan,fcInf,fcNegInf} or alpha<=0:
    raise newException(ValueError,"multinomial NB needs nonempty features and alpha>0")
  let labels=classIds(y)
  if labels.len!=x.rows: raise newException(ValueError,"incompatible NB labels")
  var mapping=initTable[int,int]()
  result=MultinomialNB(width:x.cols)
  for c in labels:
    if c notin mapping:
      mapping[c]=0
      result.classList.add(c)
  result.classList.sort()
  for i,c in result.classList: mapping[c]=i
  let nc=result.classList.len; let d=x.cols
  result.logProb=zerosOf[float64]([nc,d])
  result.logPrior=emptyOf[float64]([nc])
  let p=result.logProb.basePtr
  var n=newSeq[int](nc)
  for r in 0..<x.rows:
    let c=mapping[labels[r]]
    inc n[c]
    for i in x.rowStart(r)..<x.rowEnd(r):
      let v=x.valueAt(i)
      if v<0: raise newException(ValueError,"multinomial NB expects nonnegative features")
      p[c*d+x.columnAt(i)]+=float64(v)
  for c in 0..<nc:
    var sum=0.0
    for j in 0..<d: sum+=p[c*d+j]
    # Avoid alpha*d overflow even for huge finite alpha.
    let scale=max(alpha,sum)
    let logDen=ln(scale)+ln(sum/scale+float64(d)*(alpha/scale))
    result.logPrior.basePtr[c]=ln(float64(n[c])/float64(x.rows))
    for j in 0..<d:
      let v=p[c*d+j]
      let s=max(alpha,v)
      p[c*d+j]=ln(s)+ln(alpha/s+v/s)-logDen

proc fitMultinomialNB*(x,y:Tensor;alpha=1.0):MultinomialNB =
  fitMultinomialNB(toCSR(x),y,alpha)

proc fitMultinomialNB*(x:CsrMatrix;y:Tensor;sampleWeight:Tensor;alpha=1.0):MultinomialNB =
  ## Frequency weights: raw mass scales token counts, so the absolute
  ## pseudo-count alpha retains its meaning and is not rescaled.
  if x==nil or x.rows<=0 or x.cols<=0 or
     classify(alpha) in {fcNan,fcInf,fcNegInf} or alpha<=0:
    raise newException(ValueError,"multinomial NB needs nonempty features and alpha>0")
  let weight=checkedSampleWeights(sampleWeight,x.rows)
  let lab=weightedClassRows(y,weight.values,x.rows)
  for i in 0..<x.nnz:
    if x.valueAt(i)<0: raise newException(ValueError,"multinomial NB expects nonnegative features")
  let nc=lab.ids.len; let d=x.cols
  result=MultinomialNB(width:d,classList:lab.ids,
    logProb:zerosOf[float64]([nc,d]),logPrior:emptyOf[float64]([nc]))
  let p=result.logProb.basePtr
  for r in lab.active:
    let c=lab.index[r]
    for i in x.rowStart(r)..<x.rowEnd(r):
      p[c*d+x.columnAt(i)]+=weight.values[r]*float64(x.valueAt(i))
  for c in 0..<nc:
    var sum=0.0
    for j in 0..<d: sum+=p[c*d+j]
    let scale=max(alpha,sum)
    let logDen=ln(scale)+ln(sum/scale+float64(d)*(alpha/scale))
    result.logPrior.basePtr[c]=ln(lab.mass[c]/weight.total)
    for j in 0..<d:
      let v=p[c*d+j]
      let s=max(alpha,v)
      p[c*d+j]=ln(s)+ln(alpha/s+v/s)-logDen

proc fitMultinomialNB*(x,y:Tensor;sampleWeight:Tensor;alpha=1.0):MultinomialNB =
  fitMultinomialNB(toCSR(x),y,sampleWeight,alpha)

proc checkPrediction(m:MultinomialNB;x:CsrMatrix) =
  if m==nil or x==nil or x.cols!=m.width: raise newException(ValueError,"NB feature mismatch")
  for i in 0..<x.nnz:
    if x.valueAt(i)<0: raise newException(ValueError,"multinomial NB expects nonnegative features")

proc predictCore(m:MultinomialNB;x:CsrMatrix;probabilities:bool):Tensor =
  checkPrediction(m,x)
  let nc=m.classList.len; let d=m.width
  result=empty([x.rows,if probabilities: nc else: 1])
  let pr=result.basePtr; let lp=m.logProb.basePtr; let prior=m.logPrior.basePtr
  let labels=m.classList
  parallelForWork(x.rows,float64(x.nnz)*float64(nc)+float64(x.rows)*float64(nc),
    proc(first,last:int) {.gcsafe.} =
      let scores=emptyOf[float64]([nc])
      let ps=scores.basePtr
      for r in first..<last:
        let start=x.rowStart(r); let stop=x.rowEnd(r)
        var best=0
        for c in 0..<nc:
          var score=prior[c]
          for i in start..<stop:
            score+=float64(x.valueAt(i))*lp[c*d+x.columnAt(i)]
          ps[c]=score
          if score>ps[best]: best=c
        if probabilities:
          var denom=0.0
          for c in 0..<nc: denom+=exp(ps[c]-ps[best])
          for c in 0..<nc: pr[r*nc+c]=Scalar(exp(ps[c]-ps[best])/denom)
        else: pr[r]=Scalar(labels[best]))

proc predictMultinomialNB*(m:MultinomialNB;x:CsrMatrix):Tensor =
  predictCore(m,x,false)
proc predictMultinomialProba*(m:MultinomialNB;x:CsrMatrix):Tensor =
  ## Columns correspond to sorted classes(m).
  predictCore(m,x,true)
proc predictMultinomialNB*(m:MultinomialNB;x:Tensor):Tensor =
  predictMultinomialNB(m,toCSR(x))
proc predictMultinomialProba*(m:MultinomialNB;x:Tensor):Tensor =
  predictMultinomialProba(m,toCSR(x))

proc classicWidth*(m:MultinomialNB):int =
  codecCheck(m!=nil and m.width>0,"invalid multinomial NB model")
  checkIds(m.classList)
  checkedShape(m.logProb,[m.classList.len,m.width])
  checkedShape(m.logPrior,[m.classList.len])
  m.width
proc encodeClassicPayload*(w:var ClassicWriter;m:MultinomialNB) =
  w.putInt(classicWidth(m)); w.putIds(m.classList)
  w.putTensor(m.logProb); w.putTensor(m.logPrior)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[MultinomialNB]):MultinomialNB =
  result=MultinomialNB(width:r.getInt(),classList:r.getIds())
  result.logProb=r.getTensor(float64); result.logPrior=r.getTensor(float64)
  discard classicWidth(result)
  for i in 0..<result.logPrior.numel: codecCheck(result.logPrior.basePtr[i]<=0,"invalid NB prior")
  # Log probabilities may be a tiny positive value due to FP64 roundoff
  # in a one-feature vocabulary; do not reject valid trained models.
  for i in 0..<result.logProb.numel: codecCheck(result.logProb.basePtr[i]<=1e-12,"invalid NB probability")
