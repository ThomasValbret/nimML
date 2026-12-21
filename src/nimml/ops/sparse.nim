## Canonical immutable CSR matrices, using memory-accounted tensor storage.
## Column indices strictly increasing per row; no explicit zero/nonfinite values.
import std/[math,algorithm]
import ../core/[alloc,tensor]
import ../parallel/pool

type
  CsrMatrix* = ref object
    nRows,nCols:int
    offsets,columns:TensorOf[int64]
    values:Tensor
  CooEntry* = tuple[row,col:int,value:Scalar]

proc finiteSparse(v:float64):bool {.inline.} =
  classify(v) notin {fcNan,fcInf,fcNegInf}

proc checkDims(rows,cols:int) =
  if rows<0 or cols<0 or rows==high(int) or cols==high(int):
    raise newException(ValueError,"invalid CSR dimensions")

proc newCsr(rows,cols,nnz:int):CsrMatrix =
  checkDims(rows,cols)
  CsrMatrix(nRows:rows,nCols:cols,offsets:zerosOf[int64]([rows+1]),
    columns:emptyOf[int64]([nnz]),values:empty([nnz]))

proc requireCsr(a:CsrMatrix) {.inline.} =
  if a==nil: raise newException(ValueError,"nil CSR matrix")

proc shape*(a:CsrMatrix):seq[int] =
  requireCsr(a)
  @[a.nRows,a.nCols]
proc rows*(a:CsrMatrix):int =
  requireCsr(a); a.nRows
proc cols*(a:CsrMatrix):int =
  requireCsr(a); a.nCols
proc nnz*(a:CsrMatrix):int =
  requireCsr(a); a.values.numel
proc rowStart*(a:CsrMatrix;r:int):int =
  requireCsr(a)
  if r<0 or r>=a.nRows: raise newException(ValueError,"invalid CSR row")
  int(a.offsets.basePtr[r])
proc rowEnd*(a:CsrMatrix;r:int):int =
  requireCsr(a)
  if r<0 or r>=a.nRows: raise newException(ValueError,"invalid CSR row")
  int(a.offsets.basePtr[r+1])
proc columnAt*(a:CsrMatrix;i:int):int =
  requireCsr(a)
  if i<0 or i>=a.nnz: raise newException(ValueError,"invalid CSR entry")
  int(a.columns.basePtr[i])
proc valueAt*(a:CsrMatrix;i:int):Scalar =
  requireCsr(a)
  if i<0 or i>=a.nnz: raise newException(ValueError,"invalid CSR entry")
  a.values.basePtr[i]
proc storageBytes*(a:CsrMatrix):int64 =
  ## Payload only: excludes allocation alignment and object metadata.
  requireCsr(a)
  int64(a.nRows+1)*8+int64(a.nnz)*12

proc csrMatrix*(rows,cols:int;rowOffsets,colIndices:openArray[int];values:openArray[Scalar]):CsrMatrix =
  checkDims(rows,cols)
  if rowOffsets.len!=rows+1 or rowOffsets[0]!=0 or
     colIndices.len!=values.len or rowOffsets[^1]!=values.len:
    raise newException(ValueError,"invalid CSR array lengths")
  # Validate the entire input before allocation/indexing.
  for r in 0..<rows:
    if rowOffsets[r]<0 or rowOffsets[r+1]<rowOffsets[r] or rowOffsets[r+1]>values.len:
      raise newException(ValueError,"invalid CSR row offsets")
    var last= -1
    for i in rowOffsets[r]..<rowOffsets[r+1]:
      let c=colIndices[i]; let v=values[i]
      if c<=last or c>=cols or not finiteSparse(v) or v==0:
        raise newException(ValueError,"noncanonical CSR entry")
      last=c
  result=newCsr(rows,cols,values.len)
  for i,v in rowOffsets: result.offsets.basePtr[i]=int64(v)
  for i,v in colIndices: result.columns.basePtr[i]=int64(v)
  for i,v in values: result.values.basePtr[i]=v

proc csrFromCOO*(rows,cols:int;entries:openArray[CooEntry]):CsrMatrix =
  ## Deterministic duplicate sum (FP64), zero cancellation removed.
  checkDims(rows,cols)
  var sorted= @entries
  for e in sorted:
    if e.row<0 or e.row>=rows or e.col<0 or e.col>=cols or not finiteSparse(e.value):
      raise newException(ValueError,"invalid COO entry")
  sorted.sort(proc(a,b:CooEntry):int =
    result=cmp(a.row,b.row)
    if result==0: result=cmp(a.col,b.col))
  var rp=newSeq[int](rows+1)
  var ci:seq[int]
  var vv:seq[Scalar]
  var i=0
  while i<sorted.len:
    let r=sorted[i].row; let c=sorted[i].col
    var sum=0.0
    while i<sorted.len and sorted[i].row==r and sorted[i].col==c:
      sum+=float64(sorted[i].value); inc i
    if not finiteSparse(sum) or abs(sum)>3.4028234663852886e38:
      raise newException(ValueError,"COO sum exceeds Float32")
    let v=Scalar(sum)
    if v!=0:
      ci.add(c); vv.add(v); inc rp[r+1]
  for r in 0..<rows: rp[r+1]+=rp[r]
  csrMatrix(rows,cols,rp,ci,vv)

proc toCSR*(x:Tensor;zeroTolerance=0.0):CsrMatrix =
  if x==nil or x.shape.len!=2 or not finiteSparse(zeroTolerance) or zeroTolerance<0:
    raise newException(ValueError,"CSR conversion needs a matrix and nonnegative tolerance")
  let x=x.contiguous
  let r=x.shape[0]; let c=x.shape[1]; let p=x.basePtr
  var n=0
  for i in 0..<x.numel:
    if not finiteSparse(p[i]): raise newException(ValueError,"nonfinite dense entry")
    if abs(float64(p[i]))>zeroTolerance: inc n
  result=newCsr(r,c,n)
  var at=0
  for i in 0..<r:
    for j in 0..<c:
      let v=p[i*c+j]
      if abs(float64(v))>zeroTolerance:
        result.columns.basePtr[at]=int64(j)
        result.values.basePtr[at]=v
        inc at
    result.offsets.basePtr[i+1]=int64(at)

proc toDense*(a:CsrMatrix):Tensor =
  requireCsr(a)
  result=zeros([a.nRows,a.nCols])
  for r in 0..<a.nRows:
    for i in int(a.offsets.basePtr[r])..<int(a.offsets.basePtr[r+1]):
      result.basePtr[r*a.nCols+int(a.columns.basePtr[i])]=a.values.basePtr[i]

proc transposeCSR*(a:CsrMatrix):CsrMatrix =
  requireCsr(a)
  result=newCsr(a.nCols,a.nRows,a.nnz)
  let rp=result.offsets.basePtr
  for i in 0..<a.nnz: inc rp[int(a.columns.basePtr[i])+1]
  for c in 0..<a.nCols: rp[c+1]+=rp[c]
  let next=emptyOf[int64]([a.nCols])
  for c in 0..<a.nCols: next.basePtr[c]=rp[c]
  for r in 0..<a.nRows:
    for i in int(a.offsets.basePtr[r])..<int(a.offsets.basePtr[r+1]):
      let c=int(a.columns.basePtr[i])
      let p=int(next.basePtr[c]); inc next.basePtr[c]
      result.columns.basePtr[p]=int64(r)
      result.values.basePtr[p]=a.values.basePtr[i]

proc csrMatmul*(a:CsrMatrix;x:Tensor):Tensor =
  ## CSR [M,N] times dense [N,K] or vector [N]; FP64 ordered reductions.
  ## No dense copy of A. Independent output rows use existing pool budget.
  requireCsr(a)
  if x==nil or x.shape.len notin [1,2] or x.shape[0]!=a.nCols:
    raise newException(ValueError,"CSR matmul: incompatible RHS")
  let xc=x.contiguous
  let k=if x.shape.len==1: 1 else: x.shape[1]
  result=empty(if x.shape.len==1: @[a.nRows] else: @[a.nRows,k])
  let rp=a.offsets.basePtr; let ci=a.columns.basePtr
  let pv=a.values.basePtr; let px=xc.basePtr; let py=result.basePtr
  if k==0 or a.nRows==0: return
  parallelForWork(a.nRows,float64(a.nnz)*float64(k)*2.0,
    proc(first,last:int) {.gcsafe.} =
      if k==1:
        for r in first..<last:
          var sum=0.0
          for i in int(rp[r])..<int(rp[r+1]):
            sum+=float64(pv[i])*float64(px[int(ci[i])])
          py[r]=Scalar(sum)
      else:
        # Reuse sparse index/value across contiguous RHS columns. Each
        # column keeps exactly the original ordered FP64 accumulation.
        let acc=emptyOf[float64]([k])
        let pa=acc.basePtr
        for r in first..<last:
          for j in 0..<k: pa[j]=0.0
          for i in int(rp[r])..<int(rp[r+1]):
            let v=float64(pv[i]); let off=int(ci[i])*k
            for j in 0..<k: pa[j]+=v*float64(px[off+j])
          for j in 0..<k: py[r*k+j]=Scalar(pa[j]))

proc gatherCsrRows*(a:CsrMatrix;indices:openArray[int]):CsrMatrix =
  ## Ordered row gather; repetitions are allowed (e.g. bootstrap). No dense
  ## intermediate. Validate and bound counts before allocating output.
  requireCsr(a)
  if indices.len==high(int): raise newException(ValueError,"too many CSR rows")
  var count=0
  for r in indices:
    let n=a.rowEnd(r)-a.rowStart(r)
    if n>high(int)-count: raise newException(ValueError,"CSR gather size overflow")
    count+=n
  result=newCsr(indices.len,a.nCols,count)
  var at=0
  for k,r in indices:
    let lo=a.rowStart(r); let hi=a.rowEnd(r)
    for i in lo..<hi:
      result.columns.basePtr[at]=a.columns.basePtr[i]
      result.values.basePtr[at]=a.values.basePtr[i]
      inc at
    result.offsets.basePtr[k+1]=int64(at)

proc selectCsrColumns*(a:CsrMatrix;indices:openArray[int]):CsrMatrix =
  ## Sorted unique source columns; output is reindexed in source order.
  ## No O(D) lookup table (important for very wide sparse inputs).
  requireCsr(a)
  var prev= -1
  for c in indices:
    if c<=prev or c>=a.nCols: raise newException(ValueError,"invalid CSR column selection")
    prev=c
  var count=0
  for i in 0..<a.nnz:
    let c=int(a.columns.basePtr[i]); let k=indices.lowerBound(c)
    if k<indices.len and indices[k]==c: inc count
  result=newCsr(a.nRows,indices.len,count)
  var at=0
  for r in 0..<a.nRows:
    for i in a.rowStart(r)..<a.rowEnd(r):
      let c=int(a.columns.basePtr[i]); let k=indices.lowerBound(c)
      if k<indices.len and indices[k]==c:
        result.columns.basePtr[at]=int64(k)
        result.values.basePtr[at]=a.values.basePtr[i]; inc at
    result.offsets.basePtr[r+1]=int64(at)

proc scaledValue(v:Scalar;divisor:float64):Scalar {.inline.} =
  let scaled=float64(v)/divisor
  if not finiteSparse(scaled) or abs(scaled)>3.4028234663852886e38:
    raise newException(ValueError,"scaled CSR entry exceeds Float32")
  Scalar(scaled)

proc divideCsrColumns*(a:CsrMatrix;divisors:openArray[float64]):CsrMatrix =
  ## Column scaling by positive finite divisors, preserving implicit zeros.
  ## Underflow to zero is removed to retain canonical representation.
  requireCsr(a)
  if divisors.len!=a.nCols: raise newException(ValueError,"CSR scale width mismatch")
  for d in divisors:
    if not finiteSparse(d) or d<=0: raise newException(ValueError,"invalid CSR scale")
  var count=0
  for i in 0..<a.nnz:
    if scaledValue(a.values.basePtr[i],divisors[int(a.columns.basePtr[i])])!=0: inc count
  result=newCsr(a.nRows,a.nCols,count)
  var at=0
  for r in 0..<a.nRows:
    for i in a.rowStart(r)..<a.rowEnd(r):
      let v=scaledValue(a.values.basePtr[i],divisors[int(a.columns.basePtr[i])])
      if v!=0:
        result.columns.basePtr[at]=a.columns.basePtr[i]
        result.values.basePtr[at]=v; inc at
    result.offsets.basePtr[r+1]=int64(at)

type CsrRowNorm* = enum crnL1,crnL2,crnMax

proc normalizeCsrRows*(a:CsrMatrix;norm=crnL2):CsrMatrix =
  ## FP64 reductions, empty rows unchanged. Output storage O(N+nnz).
  requireCsr(a)
  let divisors=emptyOf[float64]([a.nRows])
  let pd=divisors.basePtr; let rp=a.offsets.basePtr; let pv=a.values.basePtr
  parallelForWork(a.nRows,float64(a.nnz)*2+float64(a.nRows),proc(lo,hi:int) {.gcsafe.} =
    for r in lo..<hi:
      var v=0.0
      for i in int(rp[r])..<int(rp[r+1]):
        let x=float64(pv[i])
        case norm
        of crnL1: v+=abs(x)
        of crnL2: v+=x*x
        of crnMax: v=max(v,abs(x))
      if norm==crnL2: v=sqrt(v)
      pd[r]=if v==0: 1.0 else: v)
  var count=0
  for r in 0..<a.nRows:
    for i in a.rowStart(r)..<a.rowEnd(r):
      if scaledValue(a.values.basePtr[i],pd[r])!=0: inc count
  result=newCsr(a.nRows,a.nCols,count)
  var at=0
  for r in 0..<a.nRows:
    for i in a.rowStart(r)..<a.rowEnd(r):
      let v=scaledValue(a.values.basePtr[i],pd[r])
      if v!=0:
        result.columns.basePtr[at]=a.columns.basePtr[i]
        result.values.basePtr[at]=v; inc at
    result.offsets.basePtr[r+1]=int64(at)
