## Model selection on sparse row partitions with optional sample mass.
import std/[sets]
import ../core/tensor
import ../ops/sparse
import ../data/[validation,rng,sample_weights]
import ./[sparse_pipeline,pipeline,model_selection,persist_codec]

type
  SparsePipelineCandidate* = object
    name*:string
    spec*:SparsePipelineSpec
    parameters*:seq[float64]
  SparsePipelineTrial* = object
    candidateIndex*:int
    name*:string
    parameters*:seq[float64]
    evaluation*:WeightedCrossValidationResult
    objective*:float64
  SparsePipelineSearchResult* = object
    trials*:seq[SparsePipelineTrial]
    bestIndex*:int
    bestScore*:float64
    bestModel*:FittedSparsePipeline
  SparsePipelineBuilder* = proc(values:seq[float64]):SparsePipelineSpec {.closure.}
  SparseNestedSearchResult* = object
    outer*:WeightedCrossValidationResult
    selectedIndices*:seq[int]
    innerSearches*:seq[SparsePipelineSearchResult]

proc require(ok:bool;msg:string) =
  if not ok: raise newException(ValueError,msg)
proc gridSparsePipelineCandidates*(axes:openArray[ParameterAxis];builder:SparsePipelineBuilder;
    maxCandidates=10_000):seq[SparsePipelineCandidate] =
  require(builder!=nil,"missing sparse pipeline builder")
  for i,values in parameterGrid(axes,maxCandidates):
    result.add(SparsePipelineCandidate(name:"candidate-" & $i,spec:builder(values),parameters:values))
proc randomSparsePipelineCandidates*(axes:openArray[ParameterAxis];builder:SparsePipelineBuilder;
    nTrials:int;seed=0'u64;maxCandidates=10_000):seq[SparsePipelineCandidate] =
  require(builder!=nil,"missing sparse pipeline builder")
  for i,values in randomParameterGrid(axes,nTrials,seed,maxCandidates):
    result.add(SparsePipelineCandidate(name:"candidate-" & $i,spec:builder(values),parameters:values))

proc checkCandidates(candidates:openArray[SparsePipelineCandidate];maxCandidates:int) =
  require(candidates.len>0 and candidates.len<=maxCandidates,"invalid sparse candidate count")
  var names=initHashSet[string]()
  for c in candidates:
    require(c.name.len>0 and c.name notin names,"sparse candidate names must be distinct")
    names.incl(c.name)
    for v in c.parameters: require(finiteNumber(v),"nonfinite sparse candidate parameter")
proc runSearch(candidates:openArray[SparsePipelineCandidate];indices:seq[int];x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];score:WeightedScoreFn;sampleWeight:Tensor;direction:SearchDirection;
    aggregation:WeightedScoreAggregation;seed:uint64;refit:bool):SparsePipelineSearchResult =
  require(score!=nil,"missing sparse candidate score")
  validateSparseSplits(x,y,sampleWeight,folds)
  result.bestIndex= -1
  for i in indices:
    let c=candidates[i]
    let evaluation=evaluateSparsePipelineSplits(c.spec,x,y,folds,score,sampleWeight,seed)
    var objective=case aggregation
      of wsaMeanFold: evaluation.mean
      of wsaMeanByMass: evaluation.massWeightedMean
      of wsaMeanByRows: 0.0
    if aggregation==wsaMeanByRows:
      var n=0
      for size in evaluation.foldSizes: n+=size
      for f,v in evaluation.foldScores: objective+=v*float64(evaluation.foldSizes[f])/float64(n)
    require(finiteNumber(objective),"nonfinite sparse search objective")
    result.trials.add(SparsePipelineTrial(candidateIndex:i,name:c.name,parameters:c.parameters,evaluation:evaluation,objective:objective))
    if result.bestIndex<0 or (direction==sdMinimize and objective<result.bestScore) or
        (direction==sdMaximize and objective>result.bestScore):
      result.bestIndex=i; result.bestScore=objective
  if refit: result.bestModel=fitSparsePipeline(candidates[result.bestIndex].spec,x,y,sampleWeight,newRng(seed))
proc gridSearchSparsePipelines*(candidates:openArray[SparsePipelineCandidate];x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];score:WeightedScoreFn;sampleWeight:Tensor=nil;direction=sdMinimize;
    aggregation=wsaMeanByMass;seed=0'u64;refit=false;maxCandidates=10_000):SparsePipelineSearchResult =
  checkCandidates(candidates,maxCandidates)
  var indices=newSeq[int](candidates.len)
  for i in 0..<indices.len: indices[i]=i
  runSearch(candidates,indices,x,y,folds,score,sampleWeight,direction,aggregation,seed,refit)
proc randomSearchSparsePipelines*(candidates:openArray[SparsePipelineCandidate];x:CsrMatrix;y:Tensor;
    folds:openArray[FoldIndices];score:WeightedScoreFn;nTrials:int;sampleWeight:Tensor=nil;direction=sdMinimize;
    aggregation=wsaMeanByMass;seed=0'u64;refit=false;maxCandidates=10_000):SparsePipelineSearchResult =
  checkCandidates(candidates,maxCandidates)
  var vals=newSeq[float64](candidates.len)
  for i in 0..<vals.len: vals[i]=float64(i)
  var indices:seq[int]
  for v in randomParameterGrid([ParameterAxis(name:"candidate",values:vals)],nTrials,seed xor 0x9e3779b97f4a7c15'u64,maxCandidates):
    indices.add(int(v[0]))
  runSearch(candidates,indices,x,y,folds,score,sampleWeight,direction,aggregation,seed,refit)

proc nestedSearchSparsePipelines*(candidates:openArray[SparsePipelineCandidate];x:CsrMatrix;y:Tensor;
    outerFolds:openArray[FoldIndices];inner:WeightedInnerSplitBuilder;score:WeightedScoreFn;sampleWeight:Tensor=nil;
    direction=sdMinimize;aggregation=wsaMeanByMass;seed=0'u64;maxCandidates=10_000):SparseNestedSearchResult =
  ## Inner callbacks get only copies of the outer-training rows, with
  ## unit weights when the caller uses unweighted fitting.
  checkCandidates(candidates,maxCandidates)
  require(inner!=nil and score!=nil,"missing sparse inner splits or score")
  validateSparseSplits(x,y,sampleWeight,outerFolds)
  let rng=newRng(seed)
  for f in outerFolds:
    let foldSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let xt=gatherCsrRows(x,f.train); let yt=sparseGatherTensor(y,f.train)
    let wt=if sampleWeight==nil: nil else: sparseGatherTensor(sampleWeight,f.train)
    var local=newSeq[int](f.train.len)
    for i in 0..<local.len: local[i]=i
    let win=if wt==nil: ones([f.train.len,1]) else: sparseGatherTensor(wt,local)
    let innerFolds=inner(sparseGatherTensor(yt,local),win,@(f.train),foldSeed)
    var search=gridSearchSparsePipelines(candidates,xt,yt,innerFolds,score,wt,direction,aggregation,foldSeed,true,maxCandidates)
    let wtest=if sampleWeight==nil: ones([f.test.len,1]) else: sparseGatherTensor(sampleWeight,f.test)
    let total=checkedSampleWeights(wtest,f.test.len).total
    let v=score(search.bestModel.predict(gatherCsrRows(x,f.test)),sparseGatherTensor(y,f.test),wtest)
    require(finiteNumber(v),"nonfinite sparse outer score")
    search.bestModel=nil
    result.selectedIndices.add(search.bestIndex); result.innerSearches.add(move(search))
    result.outer.foldScores.add(v); result.outer.foldWeights.add(total); result.outer.foldSizes.add(f.test.len)
  result.outer.summarizeWeightedFolds()
