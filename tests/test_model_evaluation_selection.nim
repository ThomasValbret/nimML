## Analytic and independent-oracle cases for evaluation and model selection.
import std/[math,sets]
import nimml
import nimml/classic/persist_codec

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-6) =
  doAssert abs(a-b)<=tol, $a & " != " & $b
proc exact(a,b:Tensor) =
  doAssert a.shape==b.shape
  for i in 0..<a.numel: doAssert a.basePtr[i]==b.basePtr[i]
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let y=data([4],[9'f32,9,-3,-3])
let pred=data([4],[9'f32,-3,-3,42])
let order=[9,-3,42]
let report=classificationReport(pred,y,order)
doAssert report.confusion.shape== @[3,3]
for i,v in [1'i64,1,0,0,1,1,0,0,0]: doAssert report.confusion.basePtr[i]==v
near(report.accuracy,0.5); near(report.balancedAccuracy,0.5)
near(report.classes[0].scores.precision,1)
near(report.classes[0].scores.f1,2.0/3)
near(report.classes[1].scores.f1,0.5)
doAssert not report.classes[2].scores.recallDefined
doAssert report.classes[2].scores.precisionDefined
near(report.macroAverage.f1,(2.0/3+0.5)/3)
near(report.weightedAverage.f1,(2.0/3+0.5)/2)
near(report.microAverage.f1,0.5)
let missing=classificationReport(pred,y,[9,-3,42,7])
doAssert not missing.classes[3].scores.f1Defined
exact(classColumnIndices(y,order),data([4,1],[0'f32,0,1,1]))
rejects: discard classificationReport(pred,y,[9,-3])
rejects: discard classificationReport(pred,y,[9,-3,42,42])
rejects: discard classificationReport(pred,y,order,maxConfusionCells=8)
rejects: discard classColumnIndices(y,[9,-3,16_777_217])

let p=data([4,3],[0.8'f32,0.1,0.1, 0.3,0.6,0.1, 0.2,0.7,0.1, 0.1,0.4,0.5])
let pr=multiclassProbabilityReport(p,y,order)
near(pr.logLoss, -(ln(0.8)+ln(0.3)+ln(0.7)+ln(0.4))/4)
near(pr.brierScore,0.42); near(pr.accuracy,0.5)
near(topKAccuracy(p,y,order,2),1)
near(topKAccuracy(ones([4,3]),y,order,1),0.5)
near(topKAccuracy(ones([4,3]),y,order,2),1)
near(multiclassLogitNll(zeros([4,3]),y,order),ln(3.0))
let huge=data([1,3],[3e38'f32,-3e38,0])
near(multiclassLogitNll(huge,data([1],[9'f32]),order),0)
doAssert multiclassLogitNll(huge,data([1],[-3'f32]),order)>5e38
let reliability=multiclassReliability(p,y,order,bins=1)
near(reliability.bins[0].meanConfidence,0.65)
near(reliability.ece,0.15)
let bRel=binaryReliability(data([4],[0'f32,0.25,0.75,1]),data([4],[0'f32,1,0,1]),bins=2)
near(bRel.ece,0.375); near(bRel.mce,0.375)
rejects: discard multiclassProbabilityReport(ones([4,3]),y,order)
rejects: discard topKAccuracy(p,y,order,0)
rejects: discard multiclassReliability(p,y,order,0)
rejects: discard multiclassRanking(p,y,order,maxRankingEntries=11)
let ranks=multiclassRanking(p,y,order)
for k in 0..1:
  let s=empty([4]); let target=empty([4])
  for i in 0..<4:
    s.basePtr[i]=p.basePtr[i*3+k]
    target.basePtr[i]=float32(ord(int(y.basePtr[i])==order[k]))
  near(ranks.classes[k].scores.rocAuc,rocAuc(s,target))
  near(ranks.classes[k].scores.averagePrecision,averagePrecision(s,target))
doAssert not ranks.classes[2].scores.apDefined
doAssert ranks.macroAverage.rocClasses==2 and ranks.microAverage.rocDefined
let allTies=multiclassRanking(ones([4,3]),y,order)
near(allTies.microAverage.rocAuc,0.5)
near(allTies.microAverage.averagePrecision,1.0/3)
let oneClass=multiclassRanking(p,full([4],9),order,includeMicro=false,maxRankingEntries=4)
doAssert not oneClass.macroAverage.scores.rocDefined
near(oneClass.macroAverage.scores.averagePrecision,1)
doAssert not oneClass.microAverage.apDefined
# Noncontiguous score matrix.
let pt=empty([3,4])
for i in 0..<4:
  for k in 0..<3: pt.basePtr[k*4+i]=p.basePtr[i*3+k]
near(multiclassProbabilityReport(pt.transpose,y,order).brierScore,pr.brierScore)

# Calibration: exact constant-score prior, separable margins, ties and PAV.
let cy=data([4],[0'f32,1,1,1])
let cm=fitPlattScaling(ones([4]),cy)
doAssert cm.converged
near(applyPlattScaling(cm,zeros([3])).basePtr[0],0.75)
let margins=data([6],[-3'f32,-2,-1,1,2,3])
let target=data([6],[0'f32,0,0,1,1,1])
let platt=fitPlattScaling(margins,target)
doAssert platt.converged and platt.finalObjective<platt.initialObjective
let calibrated=applyPlattScaling(platt,margins)
for i in 1..<6: doAssert calibrated.basePtr[i]>=calibrated.basePtr[i-1]
near(calibrated.basePtr[0]+calibrated.basePtr[5],1)
let extremes=applyPlattScaling(platt,data([2],[-3e38'f32,3e38]))
near(extremes.basePtr[0],0); near(extremes.basePtr[1],1)
let hard=fitPlattScaling(margins,target,maxIter=1,tol=1e-15)
doAssert not hard.converged and hard.finalObjective<=hard.initialObjective
let iso=fitIsotonicCalibration(data([5],[0'f32,0,1,2,3]),data([5],[0'f32,1,0,1,1]))
doAssert iso.knotCount==4
let query=data([6],[-1'f32,0,1,1.5,2,4])
let ip=applyIsotonicCalibration(iso,query)
for i,v in [1.0/3,1.0/3,1.0/3,2.0/3,1.0,1.0]: near(ip.basePtr[i],v)
let pbytes=encodeClassicModel(platt)
let ibytes=encodeClassicModel(iso)
let platt2=decodeClassicModel(pbytes,PlattCalibration)
let iso2=decodeClassicModel(ibytes,IsotonicCalibration)
doAssert encodeClassicModel(platt2)==pbytes and encodeClassicModel(iso2)==ibytes
exact(applyPlattScaling(platt2,margins),calibrated)
exact(applyIsotonicCalibration(iso2,query),ip)
rejects: discard decodeClassicModel(pbytes,IsotonicCalibration)
rejects: discard decodeClassicModel(ibytes[0..^2],IsotonicCalibration)
rejects: discard encodeClassicModel(iso,classicLimits(maxItems=3))
rejects: discard fitPlattScaling(margins,zeros([6]))
rejects: discard fitIsotonicCalibration(margins,full([6],1))
rejects: discard applyPlattScaling(PlattCalibration(),margins)
rejects: discard applyIsotonicCalibration(IsotonicCalibration(),margins)
# Valid checksum, invalid monotonic payload.
var writer=beginClassicWrite(cmIsotonic,classicLimits())
writer.putCount(2)
writer.putF64(0); writer.putF64(1); writer.putF64(1); writer.putF64(0)
let malformed=finishClassicWrite(move(writer))
rejects: discard decodeClassicModel(malformed,IsotonicCalibration)

# Temporal validation and OOF: no future contamination.
let tx=empty([20,1]); let ty=empty([20,1])
for i in 0..<20: tx.basePtr[i]=float32(i); ty.basePtr[i]=float32(i)
let tf=timeSeriesFoldIndices(20,3,testSize=3,gap=2,maxTrainSize=5,minTrainSize=4)
doAssert tf[0].train== @[4,5,6,7,8] and tf[0].test== @[11,12,13]
doAssert tf[2].train== @[10,11,12,13,14] and tf[2].test== @[17,18,19]
rejects: discard timeSeriesFoldIndices(20,3,testSize=6,gap=2)
rejects: discard timeSeriesFoldIndices(20,3,maxTrainSize=1,minTrainSize=2)
let trainMean:EstimatorFactory=proc(x,y:Tensor;rng:Rng):PredictFn =
  var m=0'f32
  for i in 0..<y.numel: m+=y.basePtr[i]/float32(y.numel)
  result=proc(z:Tensor):Tensor=full([z.shape[0],1],m)
let spec=pipeline([],trainMean)
let oof=outOfFoldPredict(spec,tx,ty,tf)
doAssert oof.rows== @[11,12,13,14,15,16,17,18,19]
doAssert oof.foldIds== @[0,0,0,1,1,1,2,2,2]
for i in 0..<9:
  near(oof.predictions.basePtr[i],float64(6+3*(i div 3)))
  near(oof.truth.basePtr[i],float64(i+11))
let score:ScoreFn=proc(pred,truth:Tensor):float64 =
  for i in 0..<truth.numel: result+=abs(float64(pred.basePtr[i])-float64(truth.basePtr[i]))/float64(truth.numel)
let eval=crossValidateTimeSeriesPipeline(spec,tx,ty,3,score,testSize=3,gap=2,maxTrainSize=5)
near(eval.mean,6); near(eval.stddev,0)
near(score(oof.predictions,oof.truth),eval.mean)
rejects: discard crossValidatePipeline(spec,tx,ty,tf,score)
rejects: discard outOfFoldPredict(spec,tx,ty,[FoldIndices(train: @[0,1],test: @[1,2])])
rejects: discard evaluatePipelineSplits(spec,tx,ty,[tf[0],tf[0]],score)
rejects: discard evaluatePipelineSplits(spec,tx,ty,[FoldIndices(train: @[0,0],test: @[2])],score)
rejects: discard evaluatePipelineSplits(spec,tx,ty,[FoldIndices(train: @[0],test: @[20])],score)

let axes=[ParameterAxis(name:"ridge",values: @[0.0,1.0,100.0]),
          ParameterAxis(name:"other",values: @[1.0,2.0])]
let grid=parameterGrid(axes)
doAssert grid== @[@[0.0,1.0],@[0.0,2.0],@[1.0,1.0],@[1.0,2.0],@[100.0,1.0],@[100.0,2.0]]
doAssert parameterGrid([])== @[(newSeq[float64]())]
let sample=randomParameterGrid(axes,4,seed=123)
doAssert sample==randomParameterGrid(axes,4,seed=123)
doAssert toHashSet(sample).len==4
rejects: discard parameterGrid(axes,maxCandidates=5)
rejects: discard parameterGrid([ParameterAxis(name:"bad",values: @[0.0,-0.0])])
var bigAxes:seq[ParameterAxis]
for i in 0..<40: bigAxes.add(ParameterAxis(name: $i,values: @[0.0,1.0]))
when sizeof(int)==8:
  doAssert randomParameterGrid(bigAxes,5,seed=42).len==5
for i in 40..<70: bigAxes.add(ParameterAxis(name: $i,values: @[0.0,1.0]))
rejects: discard randomParameterGrid(bigAxes,2)
let builder:PipelineBuilder=proc(v:seq[float64]):PipelineSpec =
  pipeline([standardizeStep()],linearEstimator(ridge=float32(v[0])))
let candidates=gridPipelineCandidates(axes,builder)
let search=gridSearchPipelines(candidates,tx,ty,tf,score,seed=78,refit=true)
doAssert search.bestIndex==0 and search.trials.len==6 and search.bestModel!=nil
near(search.bestScore,0,1e-4)
near(score(search.bestModel.predict(tx),ty),0,1e-4)
let random=randomSearchPipelines(candidates,tx,ty,tf,score,3,seed=13)
let random2=randomSearchPipelines(candidates,tx,ty,tf,score,3,seed=13)
doAssert random.bestIndex==random2.bestIndex and random.trials==random2.trials
doAssert random.bestModel==nil
let seeds= @[PipelineCandidate(name:"one",spec:spec),PipelineCandidate(name:"two",spec:spec)]
var observed:seq[uint32]
let randomFactory:EstimatorFactory=proc(x,y:Tensor;rng:Rng):PredictFn =
  observed.add(rng.nextU32())
  trainMean(x,y,rng)
let randomSpec=pipeline([],randomFactory)
let same=gridSearchPipelines([PipelineCandidate(name:"a",spec:randomSpec),
                              PipelineCandidate(name:"b",spec:randomSpec)],tx,ty,tf,score)
doAssert same.bestIndex==0 and observed[0..2]==observed[3..5]
let inner:InnerSplitBuilder=proc(y:Tensor;original:seq[int];seed:uint64):seq[FoldIndices] =
  doAssert y.shape[0]==original.len
  for i,r in original: near(y.basePtr[i],float64(r))
  timeSeriesFoldIndices(original.len,2,testSize=1,minTrainSize=2)
let nested=nestedSearchPipelines(candidates,tx,ty,tf,inner,score)
doAssert nested.selectedIndices== @[0,0,0]
near(nested.outer.mean,0,1e-4)
for s in nested.innerSearches: doAssert s.bestModel==nil
# Aggregation can deliberately change the winning model for unequal folds.
let ux=zeros([5,1]); let uy=data([5],[0'f32,0,1,1,1])
let uneven=[FoldIndices(train: @[2,3,4],test: @[0,1]),FoldIndices(train: @[0,1],test: @[2,3,4])]
proc constant(v:float32):PipelineSpec =
  let factory:EstimatorFactory=proc(x,y:Tensor;rng:Rng):PredictFn =
    result=proc(z:Tensor):Tensor=full([z.shape[0],1],v)
  pipeline([],factory)
let choices=[PipelineCandidate(name:"zero",spec:constant(0)),PipelineCandidate(name:"one",spec:constant(1))]
let unweighted=gridSearchPipelines(choices,ux,uy,uneven,score)
let weighted=gridSearchPipelines(choices,ux,uy,uneven,score,aggregation=saWeightedByRows)
doAssert unweighted.bestIndex==0 and weighted.bestIndex==1
near(unweighted.bestScore,0.5); near(weighted.bestScore,0.4)
doAssert gridSearchPipelines(choices,ux,uy,uneven,score,direction=sdMaximize,
  aggregation=saWeightedByRows).bestIndex==0
rejects: discard gridSearchPipelines([choices[0],choices[0]],ux,uy,uneven,score)
rejects: discard gridSearchPipelines(choices,ux,uy,uneven,
  proc(p,y:Tensor):float64=NaN)
# Force the parallel Platt inference path and compare bitwise with 1 thread.
let many=empty([70_000,1])
for i in 0..<many.numel: many.basePtr[i]=float32(i mod 201-100)*0.1
let single=newExecutionContext(threads=1,deterministic=true)
let multi=newExecutionContext(threads=4,deterministic=true)
var singleOutput,multiOutput:Tensor
withContext(single): singleOutput=applyPlattScaling(platt,many)
withContext(multi): multiOutput=applyPlattScaling(platt,many)
exact(singleOutput,multiOutput)
shutdown(single); shutdown(multi)
echo "model evaluation, calibration and selection: OK"

# Fractional mass, explicit class order, and undefined mass-based support.
block:
  let w=data([4],[0.5'f32,1.5,2,0])
  let r=weightedClassificationReport(pred,y,[9,-3,42],w)
  near(r.totalWeight,4); near(r.accuracy,0.625); near(r.balancedAccuracy,0.625)
  for i,v in [0.5,1.5,0.0,0.0,2.0,0.0,0.0,0.0,0.0]:
    near(r.confusion.basePtr[i],v)
  doAssert not r.classes[2].scores.f1Defined
  near(weightedLabelAccuracy(pred,y,w),r.accuracy)
  near(weightedBalancedAccuracy(pred,y,w),r.balancedAccuracy)
  let a=data([4],[1'f32,3,6,999])
  let b=data([4],[0'f32,1,6,-999])
  near(weightedMeanAbsoluteError(a,b,w),0.875)
  near(weightedMeanSquaredError(a,b,w),1.625)
  near(weightedRootMeanSquaredError(a,b,w),sqrt(1.625))
  let probReport=weightedMulticlassProbabilityReport(p,y,order,w)
  near(probReport.logLoss,-(0.5*ln(0.8)+1.5*ln(0.3)+2*ln(0.7))/4)
  near(probReport.accuracy,0.625)
  near(weightedTopKAccuracy(p,y,order,w,2),1)
  near(weightedMulticlassLogitNll(zeros([4,3]),y,order,w),ln(3.0))
  rejects: discard weightedMeanAbsoluteError(a,b,zeros([4]))
  rejects: discard weightedMeanAbsoluteError(a,b,data([4],[1'f32,1,1,-1]))
  rejects: discard weightedMeanAbsoluteError(a,data([4],[0'f32,1,6,NaN]),w)
  rejects: discard weightedLabelAccuracy(pred,data([4],[9'f32,9,-3,1.2]),w)
  rejects: discard weightedClassificationReport(pred,y,order,w,maxConfusionCells=8)
  rejects: discard weightedMulticlassProbabilityReport(p,y,[9,-3,9],w)
  let logits=weightedMulticlassRanking(p,y,order,w)
  doAssert logits.macroAverage.rocClasses==2 and logits.macroAverage.apClasses==2
  doAssert not logits.classes[2].scores.apDefined
  doAssert logits.microAverage.rocDefined
  rejects: discard weightedMulticlassRanking(p,y,order,w,maxRankingEntries=11)

block:
  let a=data([4],[0.75'f32,0.75,0.25,1])
  let b=data([4],[1'f32,0,1,0])
  let w=data([4],[1'f32,2,3,0])
  let r=weightedBinaryRanking(a,b,w)
  near(r.rocAuc,0.125); near(r.averagePrecision,1.0/12+0.5)
  let reliability=weightedBinaryReliability(a,b,w,bins=2)
  near(reliability.bins[0].mass,3); near(reliability.bins[1].mass,3)
  doAssert reliability.bins[1].count==3
  near(reliability.ece,(0.75+0.75-1.0/3)/2)
  near(reliability.mce,0.75)
  near(weightedBinaryLogLoss(a,b,w),-(ln(0.75)+5*ln(0.25))/6)
  let undefined=weightedBinaryRanking(a,b,data([4],[0'f32,1,0,0]))
  doAssert not undefined.rocDefined and not undefined.apDefined
  rejects: discard weightedAveragePrecision(a,b,data([4],[0'f32,1,0,0]))
  rejects: discard weightedBinaryReliability(data([4],[0.75'f32,0.75,0.25,2]),b,w)

# Weighted preprocessing, persistence, and train-only weights.
block:
  let x=data([4,2],[0'f32,1e8,2,1e8,4,1e8,100,1e8])
  let w=data([4],[1'f32,2,1,0])
  let target=data([4],[0'f32,2,4,100])
  let s=fitStandardizeMatrix(x,w)
  near(s.mean.basePtr[0],2); near(s.std.basePtr[0],sqrt(2.0))
  near(s.std.basePtr[1],1)
  let m=fitMinMaxMatrix(x,w)
  near(m.lo.basePtr[0],0); near(m.hi.basePtr[0],4)
  let mapped=applyMinMax(x,m)
  near(mapped.basePtr[6],25); near(mapped.basePtr[7],0)
  let spec=persistentWeightedPipeline([standardizeStep(),lassoSelectorStep(alpha=0.01,maxFeatures=1)],
    persistentWeightedElasticNetEstimator(alpha=0.01,tolerance=1e-8))
  let fitted=fitWeightedPipeline(spec,x,target,w)
  let restored=decodeClassicModel(encodeClassicModel(fitted),FittedPipeline)
  exact(restored.predict(x),fitted.predict(x))
  doAssert encodeClassicModel(restored)==encodeClassicModel(fitted)
  rejects: discard fitPipeline(spec,x,target)
  rejects: discard fitWeightedPipeline(pipeline([],linearEstimator()),x,target,w)
  rejects: discard fitWeightedPipeline(weightedPipeline([pcaStep(1)],weightedLassoEstimator()),x,target,w)
  rejects: discard fitWeightedPipeline(weightedPipeline([varianceSelectorStep()],weightedLassoEstimator()),x,target,w)
  rejects: discard weightedRegularizedLogisticEstimator(probabilities=true)
  rejects: discard weightedRegularizedLogisticEstimator(probabilities=true,classOrder= @[1,0])
  let cls=data([4],[0'f32,1,1,0])
  let clsSpec=persistentWeightedPipeline([standardizeStep()],
    persistentWeightedRegularizedLogisticEstimator(alpha=0.1,probabilities=true,classOrder= @[0,1]))
  let fit=fitWeightedPipeline(clsSpec,x,cls,w)
  let back=decodeClassicModel(encodeClassicModel(fit),FittedPipeline)
  exact(fit.predict(x),back.predict(x))
  rejects: discard fitWeightedPipeline(weightedPipeline([],weightedRegularizedLogisticEstimator(
    probabilities=true,classOrder= @[0,1,2])),x,cls,w)

block:
  let x=data([6,1],[0'f32,1,2,3,4,5])
  let y=x.reshape([6])
  let w=data([6],[1'f32,2,3,4,5,6])
  var calls=0
  let factory:WeightedEstimatorFactory=proc(x,y,w:Tensor;rng:Rng):PredictFn =
    inc calls
    var a=0.0; var b=0.0
    for i in 0..<x.shape[0]:
      near(y.basePtr[i],x.basePtr[i]); near(w.basePtr[i],x.basePtr[i]+1)
      a+=float64(y.basePtr[i])*float64(w.basePtr[i]); b+=float64(w.basePtr[i])
    let v=float32(a/b)
    result=proc(z:Tensor):Tensor=full([z.shape[0],1],v)
  let spec=weightedPipeline([],factory)
  let score:WeightedScoreFn=weightedMeanAbsoluteError
  let folds=[FoldIndices(train: @[0,1,2],test: @[3,4]),FoldIndices(train: @[1,2,3,4],test: @[5])]
  let evaluated=evaluateWeightedPipelineSplits(spec,x,y,w,folds,score)
  doAssert evaluated.foldWeights== @[9.0,6.0]
  let oof=weightedOutOfFoldPredict(spec,x,y,w,folds)
  doAssert oof.rows== @[3,4,5] and oof.foldIds== @[0,0,1]
  exact(oof.sampleWeight,data([3,1],[4'f32,5,6]))
  near(evaluated.massWeightedMean,score(oof.predictions,oof.truth,oof.sampleWeight))
  near(evaluated.mean,(evaluated.foldScores[0]+evaluated.foldScores[1])/2)
  let before=calls
  rejects: discard evaluateWeightedPipelineSplits(spec,x,y,data([6],[1'f32,2,3,4,5,0]),folds,score)
  doAssert calls==before
  let candidates=[PipelineCandidate(name:"one",spec:spec),PipelineCandidate(name:"two",spec:spec)]
  let selected=gridSearchWeightedPipelines(candidates,x,y,w,folds,score,refit=true)
  doAssert selected.bestIndex==0 and selected.bestModel!=nil
  let random=randomSearchWeightedPipelines(candidates,x,y,w,folds,score,2,seed=12)
  doAssert random.trials.len==2
  let inner:WeightedInnerSplitBuilder=proc(yt,wt:Tensor;ids:seq[int];seed:uint64):seq[FoldIndices] =
    doAssert ids.len==yt.numel and yt.numel==wt.numel
    for i,id in ids: near(yt.basePtr[i],float64(id)); near(wt.basePtr[i],float64(id+1))
    # Poison the copies; neither the actual fit nor caller data may change.
    yt.basePtr[0]= -99; wt.basePtr[0]= -99
    @[FoldIndices(train: @[0,1],test: @[2])]
  let nested=nestedSearchWeightedPipelines(candidates,x,y,w,folds,inner,score)
  doAssert nested.selectedIndices== @[0,0]
  near(y.basePtr[0],0); near(w.basePtr[0],1)
  near(nested.outer.massWeightedMean,evaluated.massWeightedMean)
  let time=crossValidateWeightedTimeSeriesPipeline(spec,x,y,w,2,score,testSize=1,minTrainSize=2)
  doAssert time.foldWeights== @[5.0,6.0]
  doAssert crossValidateWeightedPipeline(spec,x,y,w,3,score,shuffle=false).foldScores.len==3
echo "weighted evaluation, pipelines and model selection: OK"

# Candidate ordering responds to observation mass, not merely fold size.
block:
  let x=zeros([6,1]); let y=data([6],[0'f32,0,0,1,1,1])
  let w=data([6],[1'f32,1,1,10,10,10])
  let fs=[FoldIndices(train: @[3,4,5],test: @[0,1,2]),FoldIndices(train: @[0,1,2],test: @[3,4,5])]
  proc constantWeighted(v:float32):PipelineSpec =
    let f:WeightedEstimatorFactory=proc(x,y,w:Tensor;rng:Rng):PredictFn =
      result=proc(z:Tensor):Tensor=full([z.shape[0],1],v)
    weightedPipeline([],f)
  let c=[PipelineCandidate(name:"zero",spec:constantWeighted(0)),PipelineCandidate(name:"one",spec:constantWeighted(1))]
  let score:WeightedScoreFn=weightedMeanAbsoluteError
  let mass=gridSearchWeightedPipelines(c,x,y,w,fs,score)
  let fold=gridSearchWeightedPipelines(c,x,y,w,fs,score,aggregation=wsaMeanFold)
  let rows=gridSearchWeightedPipelines(c,x,y,w,fs,score,aggregation=wsaMeanByRows)
  doAssert mass.bestIndex==1 and fold.bestIndex==0 and rows.bestIndex==0
  near(mass.bestScore,1.0/11); near(fold.bestScore,0.5)
  let groups=data([6],[0'f32,1,2,0,1,2])
  let grouped=crossValidateWeightedPipeline(c[0].spec,x,y,w,3,score,mode=cvGrouped,groups=groups,shuffle=false)
  doAssert grouped.foldWeights== @[11.0,11.0,11.0]
  let stratified=crossValidateWeightedPipeline(c[0].spec,x,y,w,3,score,mode=cvStratified,shuffle=false)
  doAssert stratified.foldWeights== @[11.0,11.0,11.0]
  near(stratified.massWeightedMean,10.0/11)
  rejects: discard gridSearchWeightedPipelines(c,x,y,w,fs,
    proc(p,y,w:Tensor):float64=NaN)
  let unit=weightedClassificationReport(y,y,[0,1],w)
  let scaled=weightedClassificationReport(y,y,[0,1],data([6],[2'f32,2,2,20,20,20]))
  near(unit.accuracy,scaled.accuracy)
  near(scaled.totalWeight,2*unit.totalWeight)
echo "weighted aggregation and fold modes: OK"
