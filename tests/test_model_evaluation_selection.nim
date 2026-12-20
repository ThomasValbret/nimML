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
