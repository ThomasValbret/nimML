## Internal common sample-weight contract for fitting and evaluation.
import std/[math,algorithm,tables]
import ../core/tensor
import ./class_labels

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}

proc checkedSampleWeights*(weights:Tensor;n:int;allowZero:bool):tuple[values:seq[float64],total:float64] =
  ## Raw weights are required at public weighted entry points. Retain mass
  ## for reports and fold aggregation; normalize only within a consumer.
  if n<=0 or weights==nil:
    raise newException(ValueError,"sampleWeight requires a nonempty tensor")
  if weights.shape.len notin [1,2] or weights.shape[0]!=n or
      (weights.shape.len==2 and weights.shape[1]!=1):
    raise newException(ValueError,"sampleWeight must have shape [N] or [N,1]")
  let w=weights.contiguous
  result.values=newSeq[float64](n)
  for i in 0..<n:
    let v=float64(w.basePtr[i])
    if not finite(v) or v<0: raise newException(ValueError,"invalid sample weight")
    result.values[i]=v
    result.total+=v
  if not finite(result.total) or (not allowZero and result.total<=0):
    raise newException(ValueError,"zero sample mass")

proc checkedSampleWeights*(weights:Tensor;n:int):tuple[values:seq[float64],total:float64] =
  checkedSampleWeights(weights,n,false)

proc sampleMass*(weights:Tensor;n:int):seq[float64] =
  if n<=0: raise newException(ValueError,"empty sample mass")
  if weights==nil:
    result=newSeq[float64](n)
    for i in 0..<n: result[i]=1.0/float64(n)
    return
  let raw=checkedSampleWeights(weights,n)
  result=raw.values
  for i in 0..<n: result[i]/=raw.total

proc weightedClassRows*(y:Tensor;weights:openArray[float64];n:int):
    tuple[ids,index,active:seq[int],mass:seq[float64]] =
  ## Validate every label, including zero-mass observations. A zero-mass
  ## class is not fitted; its index remains -1. Weights already validated
  ## by checkedSampleWeights; empty means ordinary unit mass.
  let raw=classIds(y)
  if raw.len!=n or (weights.len!=0 and weights.len!=n):
    raise newException(ValueError,"classifier label/weight count mismatch")
  var mapping=initTable[int,int]()
  result.index=newSeq[int](n)
  for i,v in raw:
    result.index[i]= -1
    if weights.len>0 and weights[i]==0: continue
    result.active.add(i)
    if v notin mapping:
      mapping[v]=0; result.ids.add(v)
  result.ids.sort()
  result.mass=newSeq[float64](result.ids.len)
  for k,v in result.ids: mapping[v]=k
  for i in result.active:
    let k=mapping[raw[i]]
    result.index[i]=k
    result.mass[k]+=(if weights.len==0: 1.0 else: weights[i])
