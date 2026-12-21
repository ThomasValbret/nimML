## Direct coverage of CSR transformations, weighted pipelines and search.
import std/[math]
import nimml
import nimml/classic/persist_codec

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-6) =
  doAssert abs(a-b)<=tol*max(1.0,abs(b)), $a & " != " & $b
proc close(a,b:Tensor;tol=1e-6) =
  doAssert a.shape==b.shape
  let a=a.contiguous; let b=b.contiguous
  for i in 0..<a.numel: near(a.basePtr[i],b.basePtr[i],tol)
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

# Sparse algebra preserves shape, order, empty rows and canonical zeros.
block:
  let x=toCSR(data([4,3],[0'f32,3,4,0,0,0,-2,0,8,1,2,0]))
  close(toDense(gatherCsrRows(x,[2,1,2,0])),data([4,3],[-2'f32,0,8,0,0,0,-2,0,8,0,3,4]))
  close(toDense(selectCsrColumns(x,[0,2])),data([4,2],[0'f32,4,0,0,-2,8,1,0]))
  doAssert gatherCsrRows(x,[]).shape== @[0,3]
  doAssert selectCsrColumns(x,[]).shape== @[4,0]
  rejects: discard gatherCsrRows(x,[4])
  rejects: discard selectCsrColumns(x,[2,0])
  rejects: discard selectCsrColumns(x,[1,1])
  rejects: discard selectCsrColumns(x,[-1])
  rejects: discard divideCsrColumns(x,[1.0,0,1])
  rejects: discard divideCsrColumns(x,[1.0,1e-40,1])
  let tiny=csrMatrix(1,1,[0,1],[0],[1e-30'f32])
  doAssert divideCsrColumns(tiny,[1e30]).nnz==0
  let l1=normalizeCsrRows(x,crnL1)
  let l2=normalizeCsrRows(x)
  let mx=normalizeCsrRows(x,crnMax)
  near(toDense(l1).basePtr[1],3.0/7)
  near(toDense(l2).basePtr[1],0.6)
  near(toDense(l2).basePtr[2],0.8)
  near(toDense(mx).basePtr[6], -0.25)
  doAssert l1.nnz==x.nnz and l2.nnz==x.nnz and mx.nnz==x.nnz

# Weighted variance includes implicit zeros, positive-mass extrema only.
block:
  let x=toCSR(data([4,4],[0'f32,1e8,5,0,2,1e8+8,5,0,4,1e8+16,5,0,100,1e8+32,9,1]))
  let w=data([4],[1'f32,2,1,0])
  let v=sparseColumnVariances(x,w)
  near(v[0],2); near(v[1],32); near(v[2],0); near(v[3],0)
  let scale=fitSparseStandardize(x,w)
  near(scale.sparseScales[0],sqrt(2.0)); near(scale.sparseScales[1],sqrt(32.0))
  near(scale.sparseScales[2],1); near(scale.sparseScales[3],1)
  let back=decodeClassicModel(encodeClassicModel(scale),SparseColumnScale)
  close(toDense(applySparseScale(scale,x)),toDense(applySparseScale(back,x)))
  let maxabs=fitSparseMaxAbs(x,w)
  doAssert maxabs.sparseScales== @[4.0,100000016.0,5.0,1.0]
  let sel=fitSparseVarianceSelector(x,w,maxFeatures=1)
  doAssert sel.selectedSparseFeatures== @[1]
  let selector=decodeClassicModel(encodeClassicModel(sel),SparseFeatureSelection)
  close(toDense(applySparseSelection(sel,x)),toDense(applySparseSelection(selector,x)))
  rejects: discard fitSparseStandardize(x,zeros([4]))
  rejects: discard fitSparseStandardize(x,w,maxBytes=1)
  rejects: discard fitSparseVarianceSelector(x,w,threshold=100)
  # Extreme imbalance: avoid 1 - cumulativeMass cancellation.
  let extreme=toCSR(data([2,1],[1e20'f32,0]))
  let mass=data([2],[1e30'f32,1e-30])
  let expected=pow(float64(extreme.valueAt(0)),2)*float64(mass.basePtr[1])/float64(mass.basePtr[0])
  let observed=sparseColumnVariances(extreme,mass)[0]
  doAssert observed>0 and abs(observed/expected-1)<1e-9

# No dense allocation even with a huge logical shape; row gather and filter
# operate in O(N + nnz), independent of N*D.
block:
  let x=csrFromCOO(100_000,1_000_000,[(0,999_999,2'f32),(99_999,0,4'f32)])
  doAssert x.nnz==2 and x.storageBytes<1_000_000
  let sub=gatherCsrRows(x,[99_999,0,99_999])
  doAssert sub.shape== @[3,1_000_000] and sub.nnz==3
  let col=selectCsrColumns(sub,[0,999_999])
  close(toDense(col),data([3,2],[4'f32,0,0,2,4,0]))
  let norm=normalizeCsrRows(x)
  doAssert norm.shape==x.shape and norm.nnz==2

# Built-in persistence: regressor, logistic, NB, incremental NB, SVM.
block:
  let d=data([8,3],[1'f32,0,0,2,0,1,3,0,0,4,0,1,0,1,0,0,2,1,0,3,0,0,4,1])
  let x=toCSR(d)
  let y=data([8],[1'f32,2,3,4,-1,-2,-3,-4])
  let cls=data([8],[7'f32,7,7,7,-4,-4,-4,-4])
  let w=data([8],[0.5'f32,1,2,1,1,2,1,0])
  let regression=sparsePipeline([sparseStandardizeStep(),sparseLassoSelectorStep(alpha=0.01,maxFeatures=2)],
    sparseElasticNetEstimator(alpha=0.02,tolerance=1e-9))
  let p=fitSparsePipeline(regression,x,y,w)
  doAssert transformSparseFeatures(p,x).nnz<=x.nnz
  let bytes=encodeClassicModel(p)
  let restored=decodeClassicModel(bytes,FittedSparsePipeline)
  close(p.predict(x),restored.predict(x),0)
  doAssert encodeClassicModel(restored)==bytes
  for i in 0..<bytes.len:
    if i mod 31==0: rejects: discard decodeClassicModel(bytes[0..<i],FittedSparsePipeline)
  rejects: discard decodeClassicModel(bytes & "x",FittedSparsePipeline)
  rejects: discard decodeClassicModel(bytes,FittedPipeline)
  rejects: discard p.predict(csrFromCOO(1,4,[]))
  doAssert p.predict(csrFromCOO(0,3,[])).shape== @[0,1]
  let logspec=sparsePipeline([sparseMaxAbsStep(),sparseLogisticSelectorStep(alpha=0.02,maxFeatures=2)],
    sparseRegularizedLogisticEstimator(alpha=0.1,probabilities=true,classOrder= @[-4,7]))
  let logistic=fitSparsePipeline(logspec,x,cls,w)
  let loaded=decodeClassicModel(encodeClassicModel(logistic),FittedSparsePipeline)
  close(logistic.predict(x),loaded.predict(x),0)
  rejects: discard sparseRegularizedLogisticEstimator(probabilities=true)
  rejects: discard fitSparsePipeline(sparsePipeline([],sparseRegularizedLogisticEstimator(probabilities=true,classOrder= @[7,9])),x,cls,w)
  let models=[sparsePipeline([sparseNormalizeStep(crnL1)],sparseMultinomialNBEstimator(probabilities=true,classOrder= @[-4,7])),
    sparsePipeline([sparseMaxAbsStep()],sparseIncrementalMultinomialNBEstimator(probabilities=true,classOrder= @[-4,7])),
    sparsePipeline([],sparseLinearSVMEstimator())]
  for k,spec in models:
    let p=fitSparsePipeline(spec,x,cls)
    let back=decodeClassicModel(encodeClassicModel(p),FittedSparsePipeline)
    close(p.predict(x),back.predict(x),0)
    if k==1:
      rejects: discard fitSparsePipeline(spec,x,cls,w)
    else:
      let weighted=fitSparsePipeline(spec,x,cls,w)
      close(weighted.predict(x),decodeClassicModel(encodeClassicModel(weighted),FittedSparsePipeline).predict(x),0)

# All split paths gather only training rows/weights, partial OOF is ordered.
block:
  let x=toCSR(data([6,1],[0'f32,1,2,3,4,5]))
  let y=data([6],[0'f32,1,2,3,4,5]); let w=data([6],[1'f32,2,3,4,5,6])
  var calls=0
  let factory:SparseEstimatorFactory=proc(x:CsrMatrix;y,w:Tensor;rng:Rng):SparsePredictFn =
    inc calls
    var a=0.0; var b=0.0
    for i in 0..<x.rows:
      let v=if x.rowStart(i)==x.rowEnd(i): 0'f32 else: x.valueAt(x.rowStart(i))
      near(y.basePtr[i],v); near(w.basePtr[i],v+1)
      a+=float64(y.basePtr[i])*float64(w.basePtr[i]); b+=float64(w.basePtr[i])
    let pred=float32(a/b)
    result=proc(z:CsrMatrix):Tensor=full([z.rows,1],pred)
  let spec=sparsePipeline([],sparseCustomEstimator(factory))
  let folds=[FoldIndices(train: @[0,1,2],test: @[3,4]),FoldIndices(train: @[1,2,3,4],test: @[5])]
  let cv=evaluateSparsePipelineSplits(spec,x,y,folds,weightedMeanAbsoluteError,w)
  doAssert cv.foldWeights== @[9.0,6.0]
  let oof=sparseOutOfFoldPredict(spec,x,y,folds,w)
  doAssert oof.rows== @[3,4,5] and oof.foldIds== @[0,0,1]
  close(oof.sampleWeight,data([3,1],[4'f32,5,6]))
  near(cv.massWeightedMean,weightedMeanAbsoluteError(oof.predictions,oof.truth,oof.sampleWeight))
  let before=calls
  rejects: discard evaluateSparsePipelineSplits(spec,x,y,folds,weightedMeanAbsoluteError,data([6],[1'f32,2,3,4,5,0]))
  doAssert calls==before
  let choices=[SparsePipelineCandidate(name:"one",spec:spec),SparsePipelineCandidate(name:"two",spec:spec)]
  let best=gridSearchSparsePipelines(choices,x,y,folds,weightedMeanAbsoluteError,w,refit=true)
  doAssert best.bestIndex==0 and best.bestModel!=nil
  rejects: discard encodeClassicModel(best.bestModel)
  let random=randomSearchSparsePipelines(choices,x,y,folds,weightedMeanAbsoluteError,2,w,seed=42)
  doAssert random.bestIndex==0 and random.trials.len==2
  let inner:WeightedInnerSplitBuilder=proc(yt,wt:Tensor;ids:seq[int];seed:uint64):seq[FoldIndices] =
    for i,id in ids: near(yt.basePtr[i],float64(id)); near(wt.basePtr[i],float64(id+1))
    yt.basePtr[0]= -99; wt.basePtr[0]= -99
    @[FoldIndices(train: @[0,1],test: @[2])]
  let nested=nestedSearchSparsePipelines(choices,x,y,folds,inner,weightedMeanAbsoluteError,w)
  doAssert nested.selectedIndices== @[0,0]
  near(nested.outer.massWeightedMean,cv.massWeightedMean); near(w.basePtr[0],1); near(y.basePtr[0],0)
  let ts=crossValidateSparseTimeSeriesPipeline(spec,x,y,2,weightedMeanAbsoluteError,w,testSize=1,minTrainSize=2)
  doAssert ts.foldWeights== @[5.0,6.0]
  doAssert crossValidateSparsePipeline(spec,x,y,3,weightedMeanAbsoluteError,w,shuffle=false).foldScores.len==3
  doAssert crossValidateSparsePipeline(spec,x,y,3,weightedMeanAbsoluteError,w,mode=cvGrouped,
    groups=data([6],[1'f32,2,3,1,2,3]),shuffle=false).foldSizes== @[2,2,2]

# True parallel row normalization and weighted sparse variance parity.
block:
  var entries:seq[CooEntry]
  for i in 0..<12_000:
    for j in 0..<8:
      entries.add((i,j,float32((i+j) mod 13+1)))
  let a=csrFromCOO(12_000,8,entries)
  let w=ones([12_000])
  let s=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let m=newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
  var one,many:CsrMatrix
  var scales1,scales4:seq[float64]
  withContext(s):
    one=normalizeCsrRows(a)
    scales1=fitSparseStandardize(a,w).sparseScales
  withContext(m):
    many=normalizeCsrRows(a)
    scales4=fitSparseStandardize(a,w).sparseScales
  doAssert scales1==scales4 and one.nnz==many.nnz
  for i in 0..<one.nnz: doAssert one.valueAt(i)==many.valueAt(i) and one.columnAt(i)==many.columnAt(i)
  shutdown(s); shutdown(m)
echo "sparse-native workflows, model selection and persistence: OK"
