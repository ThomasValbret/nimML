## Sparse-only preprocessing. No centering or translation of implicit zeros.
import std/[math,algorithm]
import ../core/tensor
import ../ops/sparse
import ../parallel/pool
import ./[linear_weights,persist_codec,regularized_regression,regularized_logistic]

const
  DefaultSparseTransformBytes* = 128*1024*1024
  DefaultSparseTransformWork* = 500_000_000

type
  SparseColumnScale* = object
    scales:seq[float64]
  SparseFeatureSelection* = object
    width:int
    indices:seq[int]

proc require(ok:bool;msg:string) =
  if not ok: raise newException(ValueError,msg)
proc fitCheck(x:CsrMatrix;maxBytes,maxWork:int) =
  require(x!=nil and x.rows>0 and x.cols>0 and x.rows<=high(int) div 2,
    "sparse transform requires positive training dimensions")
  # Conservative scratch estimate: transpose, range tree, weights, moments.
  require(maxBytes>0 and 24.0*float64(x.nnz)+48.0*float64(x.rows)+96.0*float64(x.cols)<=float64(maxBytes),
    "sparse transform memory budget exceeded")
  require(maxWork>0 and 20.0*float64(x.nnz)+16.0*float64(x.rows)+16.0*float64(x.cols)+
    gapWork(x.rows,x.nnz,x.cols)<=float64(maxWork),"sparse transform work budget exceeded")

proc sparseColumnVariances*(x:CsrMatrix;sampleWeight:Tensor=nil;
    maxBytes=DefaultSparseTransformBytes;maxWork=DefaultSparseTransformWork):seq[float64] =
  ## Weighted population variance including implicit zeros. Use the same
  ## anchored FP64 range-mass implementation as sparse linear solvers.
  fitCheck(x,maxBytes,maxWork)
  let mass=sampleMass(sampleWeight,x.rows)
  let stats=sparseCenters(transposeCSR(x),mass,true)
  result=stats.norms
  for value in result:
    require(finiteNumber(value) and value>=0,"invalid sparse variance")

proc fitSparseStandardize*(x:CsrMatrix;sampleWeight:Tensor=nil;minScale=1e-7;
    maxBytes=DefaultSparseTransformBytes;maxWork=DefaultSparseTransformWork):SparseColumnScale =
  ## Standard deviation scaling equivalent to with_mean=false.
  require(finiteNumber(minScale) and minScale>0,"invalid sparse minimum scale")
  result.scales=sparseColumnVariances(x,sampleWeight,maxBytes,maxWork)
  for s in result.scales.mitems:
    let d=sqrt(s)
    s=if d<minScale: 1.0 else: d

proc fitSparseMaxAbs*(x:CsrMatrix;sampleWeight:Tensor=nil;
    maxBytes=DefaultSparseTransformBytes;maxWork=DefaultSparseTransformWork):SparseColumnScale =
  ## Ignore rows with zero weight, but validate their canonical CSR values.
  fitCheck(x,maxBytes,maxWork)
  let mass=sampleMass(sampleWeight,x.rows)
  let cols=transposeCSR(x)
  result.scales=newSeq[float64](x.cols)
  let ptrScales=cast[ptr UncheckedArray[float64]](addr result.scales[0])
  parallelForWork(x.cols,float64(x.nnz)+float64(x.cols),proc(lo,hi:int) {.gcsafe.} =
    for c in lo..<hi:
      var v=0.0
      for i in cols.rowStart(c)..<cols.rowEnd(c):
        if mass[cols.columnAt(i)]>0: v=max(v,abs(float64(cols.valueAt(i))))
      ptrScales[c]=if v==0: 1.0 else: v)

proc sparseScales*(s:SparseColumnScale):seq[float64] = s.scales
proc applySparseScale*(s:SparseColumnScale;x:CsrMatrix):CsrMatrix =
  divideCsrColumns(x,s.scales)

proc sparseSelection(width:int;scores:seq[float64];threshold:float64;maxFeatures:int):SparseFeatureSelection =
  require(width>0 and scores.len==width and finiteNumber(threshold) and threshold>=0 and
    maxFeatures>=0 and maxFeatures<=width,"invalid sparse selector options")
  result.width=width
  for i,s in scores:
    require(finiteNumber(s) and s>=0,"invalid sparse feature score")
    if s>threshold: result.indices.add(i)
  require(result.indices.len>0,"sparse selector removed every feature")
  if maxFeatures>0 and result.indices.len>maxFeatures:
    result.indices.sort(proc(a,b:int):int =
      result=cmp(scores[b],scores[a])
      if result==0: result=cmp(a,b))
    result.indices.setLen(maxFeatures)
    result.indices.sort()

proc fitSparseVarianceSelector*(x:CsrMatrix;sampleWeight:Tensor=nil;threshold=0.0;maxFeatures=0;
    maxBytes=DefaultSparseTransformBytes;maxWork=DefaultSparseTransformWork):SparseFeatureSelection =
  let scores=sparseColumnVariances(x,sampleWeight,maxBytes,maxWork)
  sparseSelection(x.cols,scores,threshold,maxFeatures)

proc fitSparseElasticNetSelector*(x:CsrMatrix;y:Tensor;sampleWeight:Tensor=nil;
    alpha=0.1;l1Ratio=0.5;minAbsCoefficient=0.0;maxFeatures=0;maxSweeps=1000;tolerance=1e-7;
    maxWork=DefaultRegularizedWork;maxBytes=DefaultRegularizedBytes):SparseFeatureSelection =
  let m=fitElasticNet(x,y,alpha,l1Ratio,true,maxSweeps,tolerance,maxWork,maxBytes,sampleWeight)
  require(m.regularizedConverged,"sparse regression selector did not converge")
  var scores=m.regularizedCoefficients
  for s in scores.mitems: s=abs(s)
  sparseSelection(x.cols,scores,minAbsCoefficient,maxFeatures)

proc fitSparseLogisticSelector*(x:CsrMatrix;y:Tensor;sampleWeight:Tensor=nil;
    alpha=0.1;l1Ratio=0.5;minAbsCoefficient=0.0;maxFeatures=0;maxIterations=2000;tolerance=1e-7;
    maxWork=DefaultLogisticWork;maxBytes=DefaultLogisticBytes):SparseFeatureSelection =
  let m=fitRegularizedLogistic(x,y,alpha,l1Ratio,true,maxIterations,tolerance,maxWork,maxBytes,sampleWeight)
  require(m.regularizedLogisticConverged,"sparse logistic selector did not converge")
  sparseSelection(x.cols,m.regularizedLogisticFeatureScores,minAbsCoefficient,maxFeatures)

proc selectedSparseFeatures*(s:SparseFeatureSelection):seq[int] = s.indices
proc applySparseSelection*(s:SparseFeatureSelection;x:CsrMatrix):CsrMatrix =
  require(x!=nil and x.cols==s.width and s.indices.len>0,"sparse selector width mismatch")
  selectCsrColumns(x,s.indices)

proc classicWidth*(s:SparseColumnScale):int =
  codecCheck(s.scales.len>0,"invalid sparse scale width")
  for v in s.scales: codecCheck(finiteNumber(v) and v>0,"invalid sparse scale")
  s.scales.len
proc classicWidth*(s:SparseFeatureSelection):int =
  codecCheck(s.width>0 and s.indices.len>0 and s.indices.len<=s.width,"invalid sparse selection size")
  var prev= -1
  for i in s.indices:
    codecCheck(i>prev and i<s.width,"invalid sparse selected column")
    prev=i
  s.width
proc encodeClassicPayload*(w:var ClassicWriter;s:SparseColumnScale) =
  discard classicWidth(s)
  w.putSeq64(s.scales)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[SparseColumnScale]):SparseColumnScale =
  result.scales=r.getSeq64()
  discard classicWidth(result)
proc encodeClassicPayload*(w:var ClassicWriter;s:SparseFeatureSelection) =
  w.putInt(classicWidth(s)); w.putCount(s.indices.len)
  for i in s.indices: w.putInt(i)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[SparseFeatureSelection]):SparseFeatureSelection =
  result.width=r.getInt()
  let n=r.getCount(8)
  result.indices=newSeq[int](n)
  for i in 0..<n: result.indices[i]=r.getInt()
  discard classicWidth(result)
