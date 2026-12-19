## Shared strict conversion for scalar class and group IDs.
import std/math
import ../core/tensor

proc checkedClassId*(v: float64): int =
  if classify(v) in {fcNan,fcInf,fcNegInf} or v!=floor(v) or
     v<float64(low(int)) or v>= -float64(low(int)):
    raise newException(ValueError,"expected a finite integer class/group ID")
  int(v)

proc classIds*(y:Tensor):seq[int] =
  if y==nil or y.shape.len notin [1,2] or
     (y.shape.len==2 and y.shape[1]!=1):
    raise newException(ValueError,"expected scalar labels [N] or [N,1]")
  let y=y.contiguous
  result=newSeq[int](y.numel)
  for i in 0..<y.numel: result[i]=checkedClassId(float64(y.basePtr[i]))
