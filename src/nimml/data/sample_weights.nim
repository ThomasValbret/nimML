## Internal common sample-weight contract for fitting and evaluation.
import std/math
import ../core/tensor

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}

proc checkedSampleWeights*(weights:Tensor;n:int):tuple[values:seq[float64],total:float64] =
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
  if not finite(result.total) or result.total<=0:
    raise newException(ValueError,"zero sample mass")

proc sampleMass*(weights:Tensor;n:int):seq[float64] =
  if n<=0: raise newException(ValueError,"empty sample mass")
  if weights==nil:
    result=newSeq[float64](n)
    for i in 0..<n: result[i]=1.0/float64(n)
    return
  let raw=checkedSampleWeights(weights,n)
  result=raw.values
  for i in 0..<n: result[i]/=raw.total
