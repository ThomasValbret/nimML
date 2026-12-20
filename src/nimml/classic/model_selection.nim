## Deterministic model selection on shared explicit train/test partitions.
## Trials are sequential; each estimator may use the current CPU context.
import std/[math,sets,algorithm]
import ../core/[alloc,tensor]
import ../data/[validation,rng]
import ./pipeline

type
  SearchDirection* = enum sdMinimize,sdMaximize
  ScoreAggregation* = enum saMeanFold,saWeightedByRows
  PipelineCandidate* = object
    name*:string
    spec*:PipelineSpec
    parameters*:seq[float64]
  PipelineTrial* = object
    candidateIndex*:int
    name*:string
    parameters*:seq[float64]
    evaluation*:CrossValidationResult
    objective*:float64
  PipelineSearchResult* = object
    trials*:seq[PipelineTrial]
    bestIndex*:int
    bestScore*:float64
    bestModel*:FittedPipeline # nil unless refit requested
  ParameterAxis* = object
    name*:string
    values*:seq[float64]
  PipelineBuilder* = proc(values:seq[float64]):PipelineSpec {.closure.}
  InnerSplitBuilder* = proc(trainTruth:Tensor;trainRows:seq[int];seed:uint64):seq[FoldIndices] {.closure.}
  NestedSearchResult* = object
    outer*:CrossValidationResult
    selectedIndices*:seq[int]
    innerSearches*:seq[PipelineSearchResult]

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc sampleIndices(n,k:int;seed:uint64):seq[int] =
  ## Floyd sampling: O(k) memory, no materialized Cartesian product.
  if k<1 or k>n: raise newException(ValueError,"invalid trial count")
  let rng=newRng(seed)
  var chosen=initHashSet[int]()
  for j in n-k..<n:
    let bound=uint64(j)+1
    let threshold=(0'u64-bound) mod bound
    var u=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    while u<threshold: u=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let i=int(u mod bound)
    chosen.incl(if i in chosen: j else: i)
  for i in chosen: result.add(i)
  result.sort()

proc gridSize(axes:openArray[ParameterAxis]):int =
  var names=initHashSet[string]()
  result=1
  for a in axes:
    if a.name.len==0 or a.name in names or a.values.len==0 or result>high(int) div a.values.len:
      raise newException(ValueError,"invalid or overflowing parameter grid")
    names.incl(a.name)
    var values=initHashSet[float64]()
    for v in a.values:
      let key=if v==0: 0.0 else: v
      if not finite(v) or key in values: raise newException(ValueError,"invalid or repeated parameter")
      values.incl(key)
    result*=a.values.len

proc combination(axes:openArray[ParameterAxis];index:int):seq[float64] =
  result=newSeq[float64](axes.len)
  var j=index
  for i in countdown(axes.high,0):
    result[i]=axes[i].values[j mod axes[i].values.len]
    j=j div axes[i].values.len

proc parameterGrid*(axes:openArray[ParameterAxis];maxCandidates=10_000):seq[seq[float64]] =
  let n=gridSize(axes)
  if n>maxCandidates: raise newException(ValueError,"parameter grid exceeds candidate budget")
  for i in 0..<n: result.add(combination(axes,i))

proc randomParameterGrid*(axes:openArray[ParameterAxis];nTrials:int;
                          seed=0'u64;maxCandidates=10_000):seq[seq[float64]] =
  let n=gridSize(axes)
  if nTrials>maxCandidates: raise newException(ValueError,"parameter sample exceeds candidate budget")
  for i in sampleIndices(n,nTrials,seed): result.add(combination(axes,i))

proc makeCandidates(values:seq[seq[float64]];builder:PipelineBuilder):seq[PipelineCandidate] =
  if builder==nil: raise newException(ValueError,"missing pipeline builder")
  for i,v in values:
    result.add(PipelineCandidate(name:"candidate-" & $i,spec:builder(v),parameters:v))
proc gridPipelineCandidates*(axes:openArray[ParameterAxis];builder:PipelineBuilder;
                             maxCandidates=10_000):seq[PipelineCandidate] =
  makeCandidates(parameterGrid(axes,maxCandidates),builder)
proc randomPipelineCandidates*(axes:openArray[ParameterAxis];builder:PipelineBuilder;
                               nTrials:int;seed=0'u64;maxCandidates=10_000):seq[PipelineCandidate] =
  makeCandidates(randomParameterGrid(axes,nTrials,seed,maxCandidates),builder)

proc checkCandidates(candidates:openArray[PipelineCandidate];maxCandidates:int) =
  if candidates.len<1 or candidates.len>maxCandidates:
    raise newException(ValueError,"invalid candidate count")
  var names=initHashSet[string]()
  for c in candidates:
    if c.name.len==0 or c.name in names: raise newException(ValueError,"candidate names must be unique")
    names.incl(c.name)
    for v in c.parameters:
      if not finite(v): raise newException(ValueError,"nonfinite candidate parameter")

proc runSearch(candidates:openArray[PipelineCandidate];indices:seq[int];x,y:Tensor;
               folds:openArray[FoldIndices];score:ScoreFn;direction:SearchDirection;
               aggregation:ScoreAggregation;seed:uint64;refit:bool):PipelineSearchResult =
  result.bestIndex= -1
  for i in indices:
    let c=candidates[i]
    let evaluation=evaluatePipelineSplits(c.spec,x,y,folds,score,seed)
    var objective=evaluation.mean
    if aggregation==saWeightedByRows:
      objective=0
      var count=0
      for n in evaluation.foldSizes: count+=n
      for f,v in evaluation.foldScores: objective+=v*(float64(evaluation.foldSizes[f])/float64(count))
    if not finite(objective) or not finite(evaluation.stddev):
      raise newException(ValueError,"nonfinite search objective or deviation")
    result.trials.add(PipelineTrial(candidateIndex:i,name:c.name,parameters:c.parameters,
                                    evaluation:evaluation,objective:objective))
    if result.bestIndex<0 or (direction==sdMinimize and objective<result.bestScore) or
       (direction==sdMaximize and objective>result.bestScore):
      result.bestIndex=i; result.bestScore=objective
  # All candidates use identical splits and fit seeds; exact ties favor
  # the lowest original candidate index, also for random search.
  if refit: result.bestModel=fitPipeline(candidates[result.bestIndex].spec,x,y,newRng(seed))

proc gridSearchPipelines*(candidates:openArray[PipelineCandidate];x,y:Tensor;
                          folds:openArray[FoldIndices];score:ScoreFn;direction=sdMinimize;
                          aggregation=saMeanFold;seed=0'u64;refit=false;
                          maxCandidates=10_000):PipelineSearchResult =
  checkCandidates(candidates,maxCandidates)
  var indices=newSeq[int](candidates.len)
  for i in 0..<indices.len: indices[i]=i
  runSearch(candidates,indices,x,y,folds,score,direction,aggregation,seed,refit)

proc randomSearchPipelines*(candidates:openArray[PipelineCandidate];x,y:Tensor;
                            folds:openArray[FoldIndices];score:ScoreFn;nTrials:int;
                            direction=sdMinimize;aggregation=saMeanFold;seed=0'u64;
                            refit=false;maxCandidates=10_000):PipelineSearchResult =
  checkCandidates(candidates,maxCandidates)
  runSearch(candidates,sampleIndices(candidates.len,nTrials,seed xor 0x9e3779b97f4a7c15'u64),
            x,y,folds,score,direction,aggregation,seed,refit)

proc rows(x:Tensor;indices:seq[int]):Tensor =
  let a=x.contiguous
  let d=if a.shape.len==1: 1 else: a.shape[1]
  result=empty([indices.len,d])
  for i,r in indices:
    copyMem(offsetPtr(result.basePtr,i*d),offsetPtr(a.basePtr,r*d),d*sizeof(Scalar))

proc nestedSearchPipelines*(candidates:openArray[PipelineCandidate];x,y:Tensor;
                            outerFolds:openArray[FoldIndices];inner:InnerSplitBuilder;score:ScoreFn;
                            direction=sdMinimize;aggregation=saMeanFold;seed=0'u64;
                            maxCandidates=10_000):NestedSearchResult =
  ## Inner split indices are LOCAL to outer training rows. No outer test
  ## features or labels enter model selection; callback must obey this
  ## contract (and preserve chronology/group semantics if relevant).
  checkCandidates(candidates,maxCandidates)
  if x==nil or y==nil or x.shape.len!=2 or x.shape[1]<1 or
     y.shape.len notin [1,2] or (y.shape.len==2 and y.shape[1]!=1) or
     x.shape[0]!=y.shape[0] or inner==nil or score==nil:
    raise newException(ValueError,"invalid nested search input")
  validatePipelineSplits(outerFolds,x.shape[0])
  let rng=newRng(seed)
  for f in outerFolds:
    let foldSeed=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
    let xt=rows(x,f.train); let yt=rows(y,f.train)
    # Pass copies so even a callback modifying inputs cannot alter fit data.
    let splits=inner(rows(yt,block:
      var ids=newSeq[int](f.train.len)
      for i in 0..<ids.len: ids[i]=i
      ids),@(f.train),foldSeed)
    var search=gridSearchPipelines(candidates,xt,yt,splits,score,direction,
                                   aggregation,foldSeed,true,maxCandidates)
    let v=score(search.bestModel.predict(rows(x,f.test)),rows(y,f.test))
    if not finite(v): raise newException(ValueError,"nonfinite outer score")
    search.bestModel=nil # retain evidence, not all fitted models
    result.selectedIndices.add(search.bestIndex)
    result.innerSearches.add(move(search))
    result.outer.foldScores.add(v)
    result.outer.foldSizes.add(f.test.len)
  for v in result.outer.foldScores: result.outer.mean+=v/float64(outerFolds.len)
  for v in result.outer.foldScores:
    result.outer.stddev+=(v-result.outer.mean)*(v-result.outer.mean)/float64(outerFolds.len)
  result.outer.stddev=sqrt(result.outer.stddev)
  if not finite(result.outer.mean) or not finite(result.outer.stddev):
    raise newException(ValueError,"nonfinite outer summary")
