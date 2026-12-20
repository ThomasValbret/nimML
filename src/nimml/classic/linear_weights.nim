## Shared sample mass validation and sparse centered-column statistics.
## Internal helpers; no change to the model serialization.
import ../core/tensor
import ../ops/sparse
import ../parallel/pool
import ./persist_codec

proc sampleMass*(weights:Tensor;n:int):seq[float64] =
  if n<=0: raise newException(ValueError,"empty sample mass")
  result=newSeq[float64](n)
  if weights==nil:
    for i in 0..<n: result[i]=1.0/float64(n)
    return
  if weights.shape.len notin [1,2] or weights.shape[0]!=n or
      (weights.shape.len==2 and weights.shape[1]!=1):
    raise newException(ValueError,"sampleWeight must have shape [N] or [N,1]")
  let w=weights.contiguous
  var total=0.0
  for i in 0..<n:
    let v=float64(w.basePtr[i])
    if not finiteNumber(v) or v<0: raise newException(ValueError,"invalid sample weight")
    result[i]=v
    total+=v
  if not finiteNumber(total) or total<=0: raise newException(ValueError,"zero sample mass")
  for i in 0..<n: result[i]/=total

proc gapWork*(n,nnz,d:int):float64 =
  ## At most two nodes per level for each gap between explicit entries.
  var levels=1
  var v=n
  while v>1: v=v div 2; inc levels
  4.0*float64(levels)*(float64(nnz)+float64(d))

proc sparseCenters*(columns:CsrMatrix;mass:seq[float64];fitIntercept:bool):
    tuple[anchors,offsets,norms:seq[float64]] =
  ## Anchor columns present in every row, so common large offsets do not
  ## destroy their variance. For other columns, implicit zero is the anchor.
  let d=columns.rows; let n=columns.cols
  # Range sum tree avoids subtracting two nearly equal cumulative masses
  # when an implicit zero has tiny but nonzero weight.
  var tree=newSeq[float64](2*n)
  for i in 0..<n: tree[n+i]=mass[i]
  for i in countdown(n-1,1): tree[i]=tree[2*i]+tree[2*i+1]
  proc rangeMass(lo,hi:int):float64 {.gcsafe.} =
    var l=lo+n; var r=hi+n
    while l<r:
      if l mod 2==1: result+=tree[l]; inc l
      if r mod 2==1: dec r; result+=tree[r]
      l=l div 2; r=r div 2
  var anchorRow=0
  while mass[anchorRow]==0: inc anchorRow
  let firstPositive=anchorRow
  result=(newSeq[float64](d),newSeq[float64](d),newSeq[float64](d))
  let a=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let o=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  let q=cast[ptr UncheckedArray[float64]](addr result.norms[0])
  let w=cast[ptr UncheckedArray[float64]](unsafeAddr mass[0])
  parallelForWork(d,float64(columns.nnz)*4+float64(d),proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      let first=columns.rowStart(j); let last=columns.rowEnd(j)
      if first==last: continue
      if fitIntercept and last-first==n: a[j]=float64(columns.valueAt(first+firstPositive))
      var missing=0.0
      var previous=0
      if fitIntercept:
        for i in first..<last:
          let weight=w[columns.columnAt(i)]
          let row=columns.columnAt(i)
          missing+=rangeMass(previous,row)
          previous=row+1
          o[j]+=weight*(float64(columns.valueAt(i))-a[j])
      for i in first..<last:
        let v=float64(columns.valueAt(i))-a[j]-o[j]
        q[j]+=w[columns.columnAt(i)]*v*v
      if fitIntercept and last-first<n:
        missing+=rangeMass(previous,n)
        q[j]+=missing*o[j]*o[j])
