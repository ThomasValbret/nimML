## External numerical/statistical oracles, frozen independently of NimML.
## Run from the repository root; the test has no Python dependency.
import std/[json,os,math,strutils]
import nimml

const fixtureDir = "tests/fixtures/independent_oracles"
var assertions=0
var location=""
# Evidence is derived only from public fixture comparisons; no raw logs.
let proofDir=getEnv("OMNITEST_PROOF_DIR")
let proofDepth=getEnv("OMNITEST_PROOF_DEPTH")
let proofCases=proofDir.len>0 and proofDepth in ["2","3"]
let proofComparisons=proofCases and proofDepth=="3"
var caseFile,comparisonFile:File
var caseActive=false
var caseStart,caseComparisons:int
var maxAbsError,maxToleranceRatio:float64
proc csvField(s:string):string =
  "\"" & s.replace("\"","\"\"") & "\""
if proofCases:
  createDir(proofDir / "2")
  caseFile=open(proofDir / "2" / "oracle-cases.csv",fmWrite)
  caseFile.writeLine("case,checks,numeric_comparisons,max_abs_error,max_tolerance_ratio,status")
  caseFile.flushFile()
if proofComparisons:
  createDir(proofDir / "3")
  comparisonFile=open(proofDir / "3" / "oracle-comparisons.csv",fmWrite)
  comparisonFile.writeLine("case,check,actual,expected,atol,rtol,abs_error,tolerance,passed")
  comparisonFile.flushFile()
proc finishProofCase(status:string) =
  if not proofCases or not caseActive: return
  caseFile.writeLine(csvField(location),",",assertions-caseStart,",",caseComparisons,",",
    maxAbsError,",",maxToleranceRatio,",",status)
  caseFile.flushFile()
  if proofComparisons: comparisonFile.flushFile()
  caseActive=false
proc check(ok:bool;message:string) =
  inc assertions
  if not ok: finishProofCase("failed")
  doAssert ok, location & ": " & message
proc near(actual,expected:float64;atol=2e-6;rtol=2e-6) =
  let error=abs(actual-expected)
  let tolerance=atol+rtol*abs(expected)
  let ok=classify(actual) notin {fcNan,fcInf,fcNegInf} and error<=tolerance
  if proofCases and caseActive:
    inc caseComparisons
    if classify(error) notin {fcNan,fcInf,fcNegInf}:
      maxAbsError=max(maxAbsError,error)
      if tolerance>0:
        let ratio=error/tolerance
        if classify(ratio) notin {fcNan,fcInf,fcNegInf}:
          maxToleranceRatio=max(maxToleranceRatio,ratio)
    if proofComparisons:
      comparisonFile.writeLine(csvField(location),",",assertions+1,",",actual,",",expected,",",
        atol,",",rtol,",",error,",",tolerance,",",ord(ok))
  check(ok, $actual & " != " & $expected)
proc floats(j:JsonNode):seq[float64] =
  for v in j: result.add(v.getFloat)
proc ints(j:JsonNode):seq[int] =
  for v in j: result.add(v.getInt)
proc tensor(j:JsonNode):Tensor =
  check(j.kind==JArray and j.len>0,"invalid fixture array")
  let width=if j[0].kind==JArray: j[0].len else: 1
  result=empty([j.len,width])
  for i in 0..<j.len:
    let v=j[i]
    if v.kind==JArray:
      check(v.len==width,"ragged fixture matrix")
      for k in 0..<width: result.basePtr[i*width+k]=Scalar(v[k].getFloat)
    else: result.basePtr[i]=Scalar(v.getFloat)
proc compare(a:Tensor;j:JsonNode;atol=2e-6;rtol=2e-6) =
  let b=tensor(j); let x=a.contiguous
  check(x.shape==b.shape,"shape " & $x.shape & " != " & $b.shape)
  for i in 0..<x.numel: near(float64(x.basePtr[i]),float64(b.basePtr[i]),atol,rtol)
proc scores(s:ClassScores;j:JsonNode) =
  near(s.precision,j[0].getFloat); near(s.recall,j[1].getFloat); near(s.f1,j[2].getFloat)
proc ranking(s:RankingScores;j:JsonNode) =
  check(s.rocDefined==(j[0].kind!=JNull),"ROC defined flag")
  check(s.apDefined==(j[1].kind!=JNull),"AP defined flag")
  if s.rocDefined: near(s.rocAuc,j[0].getFloat,1e-10,1e-10)
  if s.apDefined: near(s.averagePrecision,j[1].getFloat,1e-10,1e-10)

proc evalCase(c:JsonNode) =
  let y=tensor(c["y"])
  if c["kind"].getStr=="calibration":
    let x=tensor(c["x"]); let q=tensor(c["q"])
    let m=fitPlattScaling(x,y,l2=c["l2"].getFloat)
    check(m.converged,"Platt convergence")
    near(m.finalObjective,c["objective"].getFloat,1e-9,1e-9)
    compare(applyPlattScaling(m,q),c["platt"],atol=3e-6)
    let iso=fitIsotonicCalibration(x,y)
    compare(applyIsotonicCalibration(iso,q),c["isotonic"])
    compare(applyPlattScaling(decodeClassicModel(encodeClassicModel(m),PlattCalibration),q),c["platt"],atol=3e-6)
    compare(applyIsotonicCalibration(decodeClassicModel(encodeClassicModel(iso),IsotonicCalibration),q),c["isotonic"])
    return
  let order=ints(c["order"]); let p=tensor(c["p"]); let l=tensor(c["logits"])
  let pred=tensor(c["pred"]); let e=c["expected"]
  let r=classificationReport(pred,y,order)
  for i in 0..<order.len:
    scores(r.classes[i].scores,e["rates"][i])
    var support,predicted:int64
    for k in 0..<order.len:
      let count=e["confusion"][i][k].getInt.int64
      check(r.confusion.basePtr[i*order.len+k]==count,"confusion entry")
      support+=count; predicted+=e["confusion"][k][i].getInt.int64
    check(r.classes[i].support==support and r.classes[i].predicted==predicted,"support/predicted")
    check(r.classes[i].scores.precisionDefined==(predicted>0),"precision flag")
    check(r.classes[i].scores.recallDefined==(support>0),"recall flag")
    check(r.classes[i].scores.f1Defined==(support+predicted>0),"F1 flag")
  scores(r.macroAverage,e["averages"]["macro"])
  scores(r.microAverage,e["averages"]["micro"])
  scores(r.weightedAverage,e["averages"]["weighted"])
  near(r.balancedAccuracy,e["balanced"].getFloat)
  near(r.accuracy,e["accuracy"].getFloat)
  let pr=multiclassProbabilityReport(p,y,order)
  near(pr.logLoss,e["log_loss"].getFloat)
  near(pr.brierScore,e["brier"].getFloat)
  near(pr.accuracy,e["accuracy"].getFloat)
  near(multiclassLogitNll(l,y,order),e["logit_nll"].getFloat,1e-7,1e-10)
  for k in 1..order.len: near(topKAccuracy(l,y,order,k),e["topk"][k-1].getFloat)
  let re=multiclassReliability(p,y,order,bins=7)
  near(re.ece,e["ece"].getFloat); near(re.mce,e["mce"].getFloat)
  for i,b in re.bins:
    check(b.count==e["bins"][i][0].getInt,"bin count")
    near(b.meanConfidence,e["bins"][i][1].getFloat); near(b.accuracy,e["bins"][i][2].getFloat)
  let rk=multiclassRanking(l,y,order)
  let noMicro=multiclassRanking(l,y,order,includeMicro=false,maxRankingEntries=y.numel)
  for i in 0..<order.len:
    ranking(rk.classes[i].scores,e["ranking"][i]); ranking(noMicro.classes[i].scores,e["ranking"][i])
  ranking(rk.macroAverage.scores,e["macro"])
  ranking(rk.weightedAverage.scores,e["weighted"])
  ranking(rk.microAverage,e["micro"])
  check(not noMicro.microAverage.rocDefined and not noMicro.microAverage.apDefined,"optional micro")
  # Metamorphic: reverse column order together with class IDs. Metrics
  # invariant unless the label prediction itself uses a tied argmax.
  var reversed=newSeq[int](order.len)
  let reversedL=empty(l.shape)
  for j in 0..<order.len:
    reversed[j]=order[order.high-j]
    for i in 0..<y.numel: reversedL.basePtr[i*order.len+j]=l.basePtr[i*order.len+order.high-j]
  near(multiclassLogitNll(reversedL,y,reversed),e["logit_nll"].getFloat,1e-7,1e-10)
  ranking(multiclassRanking(reversedL,y,reversed).microAverage,e["micro"])

proc numericCase(c:JsonNode) =
  let x=tensor(c["x"]); let q=tensor(c["q"])
  if c["kind"].getStr=="regression":
    let y=tensor(c["y"]); let alpha=Scalar(c["alpha"].getFloat)
    for solver in [lrAuto,lrSVD]:
      let m=fitLinearRegression(x,y,ridge=alpha,solver=solver)
      compare(m.w,c["w"],atol=2e-4,rtol=2e-4)
      compare(predictLinearRegression(m,q),c["pred"],atol=6e-4,rtol=2e-4)
      compare(predictLinearRegression(decodeClassicModel(encodeClassicModel(m),LinearRegression),q),c["pred"],atol=6e-4,rtol=2e-4)
  else:
    let k=c["k"].getInt
    for solver in [pcaAuto,pcaSVD,pcaCovariance]:
      let m=fitPCA(x,k,solver)
      near(m.totalVar,c["total"].getFloat,1e-5,3e-5)
      for j in 0..<k: near(m.explained[j],c["ratios"][j].getFloat,2e-5,2e-5)
      let reconstructed=pcaInverse(m,pcaTransform(m,q))
      let expected=tensor(c["reconstruction"])
      check(reconstructed.shape==expected.shape,"PCA reconstruction shape")
      # Compare reconstruction (not eigenvector signs). Large offsets use
      # the local F32 ULP; small coordinates retain strict absolute error.
      for i in 0..<expected.numel:
        let refv=float64(expected.basePtr[i])
        near(reconstructed.basePtr[i],refv,atol=4e-4,rtol=1.3e-7)

proc estimatorCase(c:JsonNode) =
  let x=tensor(c["x"])
  case c["kind"].getStr
  of "nb":
    let y=tensor(c["y"]); let q=tensor(c["q"])
    let m=fitMultinomialNB(toCSR(x),y,alpha=0.75)
    check(classes(m)==ints(c["order"]),"NB class order")
    compare(predictMultinomialProba(m,toCSR(q)),c["prob"])
    compare(predictMultinomialNB(m,q),c["pred"],0,0)
    compare(predictMultinomialProba(decodeClassicModel(encodeClassicModel(m),MultinomialNB),toCSR(q)),c["prob"])
  of "gaussian","iris":
    let y=tensor(c["y"]); let q=tensor(c["q"])
    let m=fitGaussianNB(x,y)
    let p=predictGaussianNB(m,q)
    compare(p,c["pred"],0,0)
    if c["kind"].getStr=="iris":
      near(labelAccuracy(p,tensor(c["actual"])),c["accuracy"].getFloat,1e-7,1e-7)
  of "knn":
    let y=tensor(c["y"]); let q=tensor(c["q"])
    let model=fitKNN(x,y,3)
    compare(knnPredict(model,q),c["pred"],0,0)
    let query=empty([q.shape[0]*400,q.shape[1]])
    for i in 0..<query.numel: query.basePtr[i]=q.basePtr[i mod q.numel]
    let p=knnPredict(model,query)
    for i in 0..<p.numel: near(p.basePtr[i],c["pred"][i mod q.shape[0]].getFloat,0,0)
    compare(knnPredict(fitKNN(x,tensor(c["target"]),3),q,false),c["regression"])
  of "kmeans":
    let expected=ints(c["labels"])
    # KMeans is nonconvex and seed conventions differ; compare invariant
    # co-membership and the best inertia over a fixed restart budget.
    var best=Inf
    var bestLabels:seq[int]
    for seed in 1'u64..8'u64:
      let m=fitKMeans(x,3,iters=100,rng=newRng(seed))
      let p=predictKMeans(m,x)
      # Recompute actual inertia independently of the reported model field.
      var inertia=0.0
      for i,v in p:
        for j in 0..<x.shape[1]:
          let d=float64(x.basePtr[i*x.shape[1]+j])-float64(m.centers.basePtr[v*x.shape[1]+j])
          inertia+=d*d
      if inertia<best: best=inertia; bestLabels=p
    near(best,c["inertia"].getFloat,1e-4,1e-5)
    for i in 0..<expected.len:
      for j in 0..<expected.len:
        check((bestLabels[i]==bestLabels[j])==(expected[i]==expected[j]),"cluster co-membership")
  of "temporal":
    let y=tensor(c["y"]); let alphas=floats(c["alphas"])
    let folds=timeSeriesFoldIndices(x.shape[0],4,testSize=9,gap=3,maxTrainSize=24)
    for i,f in folds:
      check(f.train==ints(c["folds"][i]["train"]) and f.test==ints(c["folds"][i]["test"]),"temporal indices")
    let builder:PipelineBuilder=proc(v:seq[float64]):PipelineSpec =
      pipeline([standardizeStep()],linearEstimator(ridge=Scalar(v[0])))
    let candidates=gridPipelineCandidates([ParameterAxis(name:"ridge",values:alphas)],builder)
    let score:ScoreFn=proc(p,y:Tensor):float64=meanSquaredError(p,y)
    let r=gridSearchPipelines(candidates,x,y,folds,score)
    check(r.bestIndex==c["best"].getInt,"best grid index")
    for j,candidate in candidates:
      let oof=outOfFoldPredict(candidate.spec,x,y,folds)
      check(oof.rows==ints(c["rows"]),"OOF rows")
      compare(oof.predictions,c["predictions"][j],atol=1e-4,rtol=2e-5)
      for i,v in r.trials[j].evaluation.foldScores: near(v,c["scores"][j][i].getFloat,1e-5,1e-4)
  else: check(false,"unknown estimator case")
proc shaped(j:JsonNode):Tensor =
  let shape=ints(j["shape"]); let vals=j["values"]
  result=empty(shape)
  check(result.numel==vals.len,"flat array length")
  for i in 0..<result.numel: result.basePtr[i]=Scalar(vals[i].getFloat)
proc compareShaped(a:Tensor;j:JsonNode;atol=2e-5;rtol=3e-5) =
  let b=shaped(j); let x=a.contiguous
  check(x.shape==b.shape,"shaped result dimensions")
  for i in 0..<x.numel: near(x.basePtr[i],b.basePtr[i],atol,rtol)
proc layerCheck(l:Layer;c:JsonNode;tol=2e-5) =
  for i,key in ["w","b"]: l.params[i].copyInto(shaped(c[key]))
  let x=shaped(c["x"]); let gy=shaped(c["gy"])
  let y=forward(l,x)
  compareShaped(y,c["y"],atol=tol)
  zeroLayerGrads(l)
  let gx=backward(l,gy)
  compareShaped(gx,c["gx"],atol=tol)
  compareShaped(l.grads[0],c["gw"],atol=tol)
  compareShaped(l.grads[1],c["gb"],atol=tol)
proc neuralCase(c:JsonNode) =
  let w=ints(c["w"]["shape"])
  if c["kind"].getStr=="dense":
    let act=case c["activation"].getStr
      of "none": daNone
      of "relu": daRelu
      of "sigmoid": daSigmoid
      of "tanh": daTanh
      else: raise newException(ValueError,"unknown activation")
    let fused=denseFused(w[0],w[1],act)
    layerCheck(fused,c)
    if act==daNone: layerCheck(dense(w[0],w[1]),c)
  else:
    let s=ints(c["stride"]); let p=ints(c["padding"])
    for kernel in [ckAuto,ckDirect,ckIm2col,ckFused]:
      layerCheck(conv2d(w[1],w[0],w[2],w[3],s[0],s[1],p[0],p[1],kernel=kernel),c)
    if w[2]==3 and w[3]==3 and s== @[1,1]:
      for kernel in [ckWinograd23,ckWinograd43]:
        layerCheck(conv2d(w[1],w[0],3,3,1,1,p[0],p[1],kernel=kernel),c,tol=3e-4)

proc clusteringCase(c:JsonNode) =
  let x=tensor(c["x"]); let truth=ints(c["truth"])
  let db=fitDBSCAN(x,c["eps"].getFloat,c["min_samples"].getInt)
  let expected=ints(c["db_labels"])
  check(db.labels==expected,"DBSCAN exact assignments")
  check(db.coreIndices==ints(c["core_indices"]),"DBSCAN core indices")
  let decoded=decodeClassicModel(encodeClassicModel(db),DBSCAN)
  check(decoded.labels==db.labels and decoded.coreIndices==db.coreIndices,"DBSCAN codec")
  near(adjustedRandIndex(truth,db.labels),c["ari"].getFloat,1e-10,1e-10)
  near(normalizedMutualInfo(truth,db.labels),c["nmi"].getFloat,1e-10,1e-10)
  let sc=silhouetteReport(x,truth)
  for i,v in sc.values: near(v,c["silhouette"][i].getFloat,1e-10,1e-10)
  near(daviesBouldinScore(x,truth),c["db_index"].getFloat,1e-10,1e-10)
  let sf=silhouetteReport(x,db.labels,true)
  check(sf.values.len==c["filtered_silhouette"].len,"filtered silhouette length")
  for i,v in sf.values: near(v,c["filtered_silhouette"][i].getFloat,1e-10,1e-10)
  near(daviesBouldinScore(x,db.labels,true),c["filtered_db_index"].getFloat,1e-10,1e-10)
  for (name,lk) in [("single",linkageSingle),("complete",linkageComplete),
                  ("average",linkageAverage),("ward",linkageWard)].items:
    let h=fitAgglomerative(x,lk); let e=c["hierarchy"][name]
    for i,m in h.merges:
      near(m.distance,e["heights"][i].getFloat,1e-10,1e-10)
      check(m.size==e["sizes"][i].getInt,"hierarchy merge size")
    near(adjustedRandIndex(h.cutTree(2),ints(e["cut2"])),1,1e-12,1e-12)
    near(adjustedRandIndex(h.cutTree(3),ints(e["cut3"])),1,1e-12,1e-12)
    check(decodeClassicModel(encodeClassicModel(h),Agglomerative).merges==h.merges,"hierarchy codec")

proc anomalySelectionCase(c:JsonNode) =
  let x=tensor(c["x"])
  if c["kind"].getStr=="anomaly":
    let q=tensor(c["q"]); let k=c["k"].getInt
    let m=fitLocalOutlierFactor(x,k)
    for i,v in m.lofTrainingScores: near(v,c["lof_train"][i].getFloat,1e-8,1e-8)
    for i,v in m.lofScores(q): near(v,c["lof_query"][i].getFloat,1e-8,1e-8)
    let restored=decodeClassicModel(encodeClassicModel(m),LocalOutlierFactor)
    check(restored.lofScores(q)==m.lofScores(q),"LOF persistence")
    let forest=fitIsolationForest(x,128,64,33)
    let values=forest.isolationScores(q)
    # Exact AUC as fraction of ordered positive/negative pairs.
    var wins,pairs:float64
    let truth=ints(c["truth"])
    for i,a in truth:
      if a==1:
        for j,b in truth:
          if b==0:
            pairs+=1
            if values[i]>values[j]: wins+=1
            elif values[i]==values[j]: wins+=0.5
    check(wins/pairs>=c["iso_min_auc"].getFloat and c["iso_reference_auc"].getFloat>=c["iso_min_auc"].getFloat,"independent forest ranking")
    check(decodeClassicModel(encodeClassicModel(forest),IsolationForest).isolationScores(q)==values,"isolation persistence")
  else:
    let y=tensor(c["y"]); let labels=tensor(c["labels"]); let k=c["k"].getInt
    for i,v in varianceFeatureScores(x): near(v,c["variance"][i].getFloat,1e-10,1e-10)
    let reg=fitRegressionSelector(x,y,k); let clf=fitClassificationSelector(x,labels,k)
    for i,v in reg.featureScores: near(v,c["r2"][i].getFloat,1e-10,1e-10)
    for i,v in clf.featureScores: near(v,c["eta"][i].getFloat,1e-10,1e-10)
    check(reg.selectedFeatures==ints(c["reg_indices"]),"regression feature ranking")
    check(clf.selectedFeatures==ints(c["class_indices"]),"classification feature ranking")
    check(decodeClassicModel(encodeClassicModel(reg),FeatureSelector).selectedFeatures==reg.selectedFeatures,"selector persistence")

proc gramEntry(a,b:Tensor;i,j:int):float64 =
  let k=a.shape[1]
  for f in 0..<k: result+=float64(a.basePtr[i*k+f])*float64(b.basePtr[j*k+f])

proc projectionCase(c:JsonNode) =
  let x=tensor(c["x"]); let k=c["k"].getInt; let gamma=c["gamma"].getFloat
  if c["kind"].getStr=="kernel":
    let q=tensor(c["q"])
    let kind=if c["kernel"].getStr=="linear": kpLinear else: kpRbf
    let m=fitKernelPCA(x,k,kind,gamma)
    for i,e in m.kernelPcaEigenvalues: near(e,c["spectrum"][i].getFloat,1e-13,1e-7)
    let a=m.kernelPcaTransform(x); let b=m.kernelPcaTransform(q)
    let n=x.shape[0]; let count=n+q.shape[0]
    for i in 0..<count:
      for j in 0..<count:
        let u=if i<n: a else: b
        let v=if j<n: a else: b
        near(gramEntry(u,v,(if i<n:i else:i-n),(if j<n:j else:j-n)),
             c["gram"][i][j].getFloat,1e-7*max(1e-12,m.kernelPcaEigenvalues[0]),2e-6)
    let restored=decodeClassicModel(encodeClassicModel(m),KernelPCA).kernelPcaTransform(q)
    for i in 0..<b.numel: near(restored.basePtr[i],b.basePtr[i],0,0)
  else:
    let tol=c["tolerance"].getFloat; let scale=c["scale"].getFloat
    for name in ["reference_rbf_max","reference_gauss_max","reference_sparse_max"]:
      check(c[name].getFloat<=tol,"reference feature map quality")
    let f=newRandomFourierFeatures(x.shape[1],k,gamma,33).randomFourierTransform(x)
    let g=newRandomProjection(x.shape[1],k,rpGaussian,33).randomProjectionTransform(x)
    let a=newRandomProjection(x.shape[1],k,rpAchlioptas,33).randomProjectionTransform(x)
    for i in 0..<x.shape[0]:
      for j in 0..<x.shape[0]:
        near(gramEntry(f,f,i,j),c["rbf"][i][j].getFloat,tol,0)
        near(gramEntry(g,g,i,j),c["gram"][i][j].getFloat,tol*scale,0)
        near(gramEntry(a,a,i,j),c["gram"][i][j].getFloat,tol*scale,0)

proc multivariateCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let k=c["k"].getInt; let bins=c["bins"].getInt
  let target=if c["target"].getStr=="classification": miClassification else: miRegression
  let binning=case c["mode"].getStr
    of "discrete": miDiscrete
    of "uniform": miUniform
    else: miQuantile
  let scores=mutualInformationFeatureScores(x,y,target,bins,binning)
  for i,v in scores: near(v,c["relevance"][i].getFloat,1e-12,1e-12)
  let mi=fitMutualInformationSelector(x,y,k,target,bins,binning)
  let mrmr=fitMrmrSelector(x,y,k,target,bins,binning,c["weight"].getFloat)
  check(mi.selectedFeatures==ints(c["mi"]),"MI greedy ranking")
  check(mrmr.selectedFeatures==ints(c["mrmr"]),"mRMR independent greedy ranking")
  check(mrmr.featureScores==scores,"mRMR relevance semantics")
  let restored=decodeClassicModel(encodeClassicModel(mrmr),FeatureSelector)
  check(restored.featureScores==scores and restored.selectedFeatures==mrmr.selectedFeatures,"mRMR persistence")
  let z=restored.selectFeatures(x)
  for i in 0..<x.shape[0]:
    for j,f in restored.selectedFeatures:
      near(z.basePtr[i*k+j],x.basePtr[i*x.shape[1]+f],0,0)

proc scalableCase(c:JsonNode) =
  let x=tensor(c["x"]); let q=tensor(c["q"]); let k=c["k"].getInt
  var a,b:Tensor
  if c["kind"].getStr=="incremental":
    let m=fitIncrementalPCA(x,k,c["batch"].getInt)
    near(m.totalVar,c["total"].getFloat,1e-8,1e-11)
    for i in 0..<k: near(m.explained[i],c["ratios"][i].getFloat,1e-10,1e-10)
    for i in 0..<m.mean.numel: near(m.mean.basePtr[i],float32(c["mean"][i].getFloat),0,0)
    a=m.pcaTransform(x); b=m.pcaTransform(q)
    let restored=decodeClassicModel(encodeClassicModel(m),PCA).pcaTransform(q)
    for i in 0..<b.numel: near(restored.basePtr[i],b.basePtr[i],0,0)
  else:
    let kind=if c["kernel"].getStr=="linear": kpLinear else: kpRbf
    let m=fitNystromLandmarks(x,k,kind,c["gamma"].getFloat)
    for i in 0..<k: near(m.nystromEigenvalues[i],c["spectrum"][i].getFloat,1e-10,1e-10)
    a=m.nystromTransform(x); b=m.nystromTransform(q)
    let restored=decodeClassicModel(encodeClassicModel(m),Nystrom).nystromTransform(q)
    for i in 0..<b.numel: near(restored.basePtr[i],b.basePtr[i],0,0)
  let n=x.shape[0]; let total=n+q.shape[0]
  var scale=1.0
  for i in 0..<total: scale=max(scale,abs(c["gram"][i][i].getFloat))
  for i in 0..<total:
    let u=if i<n: a else: b
    for j in 0..<total:
      let v=if j<n: a else: b
      near(gramEntry(u,v,(if i<n:i else:i-n),(if j<n:j else:j-n)),
           c["gram"][i][j].getFloat,3e-7*scale,2e-6)

proc onlineCase(c:JsonNode) =
  let x=tensor(c["x"]); let q=tensor(c["q"])
  let batch=c["batch"].getInt; let epochs=c["epochs"].getInt
  if c["kind"].getStr=="linear":
    let y=tensor(c["y"]); let ids=ints(c["classes"])
    let rate=c["rate"].getFloat; let l2=c["l2"].getFloat; let decay=c["decay"].getFloat
    var m=if ids.len==0: newOnlineRegressor(x.shape[1],rate,l2,decay)
          else: newOnlineClassifier(x.shape[1],ids,rate,l2,decay)
    for e in 0..<epochs:
      var start=0
      while start<x.shape[0]:
        let stop=min(start+batch,x.shape[0])
        m.partialFitOnline(x.slice(0,start,stop),y.slice(0,start,stop))
        m=decodeClassicModel(encodeClassicModel(m),OnlineLinear)
        start=stop
    let w=m.onlineWeights
    for i in 0..<w.shape[0]:
      for j in 0..<w.shape[1]:
        near(w.basePtr[i*w.shape[1]+j],c["weights"][i][j].getFloat,1e-12,1e-12)
    check(m.onlineUpdates==c["updates"].getInt,"online update count")
    check(m.onlineSampleCount==epochs*x.shape[0],"online sample count")
    compare(m.onlinePredict(q),c["pred"])
    if ids.len>0: compare(m.onlineProbabilities(q),c["prob"])
  else:
    var m=newMiniBatchKMeans(tensor(c["initial"]))
    for e in 0..<epochs:
      var start=0
      while start<x.shape[0]:
        let stop=min(start+batch,x.shape[0])
        m.partialFitMiniBatchKMeans(x.slice(0,start,stop))
        m=decodeClassicModel(encodeClassicModel(m),MiniBatchKMeans)
        start=stop
    let centers=m.miniBatchCenters
    for i in 0..<centers.shape[0]:
      for j in 0..<centers.shape[1]:
        near(centers.basePtr[i*centers.shape[1]+j],c["centers"][i][j].getFloat,1e-7,1e-15)
    check(m.miniBatchCounts==ints(c["counts"]),"cluster counts")
    check(m.predictMiniBatchKMeans(q)==ints(c["pred"]),"cluster labels")
    near(m.miniBatchInertia(q),c["inertia"].getFloat,1e-6,1e-8)

proc regularizedCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let q=tensor(c["q"])
  let alpha=c["alpha"].getFloat; let ratio=c["ratio"].getFloat
  let m=fitElasticNet(x,y,alpha,ratio,c["intercept"].getBool,maxSweeps=10000,tolerance=1e-11)
  check(m.regularizedConverged,"KKT convergence")
  check(m.regularizedRelativeKkt<=1e-11,"normalized KKT bound")
  let w=m.regularizedCoefficients
  for i,v in w: near(v,c["weights"][i].getFloat,2e-8,2e-8)
  near(m.regularizedIntercept,c["bias"].getFloat,2e-8,2e-8)
  near(m.regularizedObjective,c["objective"].getFloat,1e-9,1e-9)
  check(m.regularizedSelectedFeatures==ints(c["selected"]),"exact sparse support")
  compare(m.regularizedPredict(q),c["pred"],atol=2e-6,rtol=2e-6)
  let restored=decodeClassicModel(encodeClassicModel(m),RegularizedRegression)
  check(encodeClassicModel(restored)==encodeClassicModel(m),"exact model round trip")
  compare(restored.regularizedPredict(q),c["pred"],atol=2e-6,rtol=2e-6)
  if ratio>0 and c["intercept"].getBool and m.regularizedSelectedFeatures.len>0:
    let selector=fitElasticNetSelector(x,y,alpha,ratio,maxSweeps=10000,tolerance=1e-11)
    check(selector.selectedFeatures==ints(c["selected"]),"selector support")
    let rec=decodeClassicModel(encodeClassicModel(selector),FeatureSelector)
    check(rec.selectedFeatures==selector.selectedFeatures,"selector round trip")


proc incrementalCase(c:JsonNode) =
  let x=tensor(c["x"]); let q=tensor(c["q"]); let batch=c["batch"].getInt
  let n=x.shape[0]; let d=x.shape[1]
  if c["kind"].getStr=="standard":
    var m=newIncrementalStandardizer(d)
    var merged=newIncrementalStandardizer(d)
    for start in countup(0,n-1,batch):
      let chunk=x.slice(0,start,min(n,start+batch))
      m.partialFitStandardizer(chunk)
      m=decodeClassicModel(encodeClassicModel(m),IncrementalStandardizer)
      merged.mergeStandardizers(fitIncrementalStandardizer(chunk))
    for model in [m,merged]:
      check(model.incrementalSampleCount==n,"sample count")
      for j in 0..<d:
        near(model.incrementalMean[j],c["mean"][j].getFloat,1e-7,1e-15)
        near(model.incrementalVariance[j],c["var"][j].getFloat,1e-7,1e-10)
      compare(model.incrementalStandardize(q),c["pred"])
  else:
    let y=tensor(c["y"]); let ids=ints(c["classes"]); let smooth=c["smoothing"].getFloat
    if c["kind"].getStr=="gaussian":
      var m=newIncrementalGaussianNB(d,ids,smooth)
      var merged=newIncrementalGaussianNB(d,ids,smooth)
      for start in countup(0,n-1,batch):
        let stop=min(n,start+batch)
        let xx=x.slice(0,start,stop); let yy=y.slice(0,start,stop)
        m.partialFitGaussianNB(xx,yy)
        m=decodeClassicModel(encodeClassicModel(m),IncrementalGaussianNB)
        merged.mergeGaussianNB(fitIncrementalGaussianNB(xx,yy,smoothing=smooth,classes=ids))
      for model in [m,merged]:
        check(model.incrementalCounts==ints(c["counts"]),"Gaussian counts")
        let mu=model.incrementalGaussianMeans; let v=model.incrementalGaussianVariances
        for i in 0..<ids.len:
          for j in 0..<d:
            near(mu.basePtr[i*d+j],c["means"][i][j].getFloat,1e-7,1e-15)
            near(v.basePtr[i*d+j],c["var"][i][j].getFloat,1e-7,1e-10)
        compare(model.predictIncrementalGaussianProba(q),c["prob"])
        compare(model.predictIncrementalGaussianNB(q),c["pred"])
    else:
      var m=newIncrementalMultinomialNB(d,ids,smooth)
      var merged=newIncrementalMultinomialNB(d,ids,smooth)
      for start in countup(0,n-1,batch):
        let stop=min(n,start+batch)
        let xx=x.slice(0,start,stop); let yy=y.slice(0,start,stop)
        m.partialFitMultinomialNB(xx,yy)
        m=decodeClassicModel(encodeClassicModel(m),IncrementalMultinomialNB)
        merged.mergeMultinomialNB(fitIncrementalMultinomialNB(toCSR(xx),yy,alpha=smooth,classes=ids))
      for model in [m,merged]:
        check(model.incrementalCounts==ints(c["counts"]),"Multinomial counts")
        let sums=model.incrementalFeatureCounts
        for i in 0..<ids.len:
          for j in 0..<d: near(sums.basePtr[i*d+j],c["sums"][i][j].getFloat,1e-10,1e-10)
        compare(model.predictIncrementalMultinomialProba(q),c["prob"])
        compare(model.predictIncrementalMultinomialProba(toCSR(q)),c["prob"])
        compare(model.predictIncrementalMultinomialNB(q),c["pred"])
        compare(model.predictIncrementalMultinomialNB(toCSR(q)),c["pred"])


proc regularizedLogisticCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let q=tensor(c["q"])
  let alpha=c["alpha"].getFloat; let ratio=c["ratio"].getFloat
  let m=fitRegularizedLogistic(x,y,alpha,ratio,c["intercept"].getBool,maxIterations=10000,tolerance=1e-7)
  check(m.regularizedLogisticConverged,"logistic KKT convergence " & $m.regularizedLogisticKkt)
  check(m.regularizedLogisticClasses==ints(c["classes"]),"classes")
  near(m.regularizedLogisticObjective,c["objective"].getFloat,2e-10,2e-9)
  let w=m.regularizedLogisticCoefficients
  # Pure multinomial L1 can have nonunique weights; predictions and objective matter.
  if ratio<1 or m.regularizedLogisticClasses.len==2:
    for i in 0..<w.shape[0]:
      for j in 0..<w.shape[1]: near(w.basePtr[i*w.shape[1]+j],c["coef"][i][j].getFloat,2e-6,2e-6)
  compare(m.predictRegularizedLogisticProba(q),c["prob"],atol=5e-6,rtol=5e-6)
  compare(m.predictRegularizedLogistic(q),c["pred"])
  if ratio>0 and (ratio<1 or m.regularizedLogisticClasses.len==2):
    check(m.regularizedLogisticSelectedFeatures(1e-7)==ints(c["support"]),"feature support")
  let restored=decodeClassicModel(encodeClassicModel(m),RegularizedLogistic)
  check(encodeClassicModel(restored)==encodeClassicModel(m),"exact model round trip")
  compare(restored.predictRegularizedLogisticProba(q),c["prob"],atol=5e-6,rtol=5e-6)

proc weightedLinearCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let q=tensor(c["q"]); let mass=tensor(c["mass"])
  let alpha=c["alpha"].getFloat; let ratio=c["ratio"].getFloat; let intercept=c["intercept"].getBool
  let sx=toCSR(x); let sq=toCSR(q)
  if c["kind"].getStr=="regression":
    let a=fitElasticNet(x,y,mass,alpha,ratio,intercept,tolerance=1e-9)
    let b=fitElasticNet(sx,y,alpha,ratio,intercept,tolerance=1e-9,sampleWeight=mass)
    for m in [a,b]:
      check(m.regularizedConverged,"weighted regression KKT")
      near(m.regularizedObjective,c["objective"].getFloat,1e-9,1e-9)
      near(m.regularizedIntercept,c["bias"].getFloat,2e-6,2e-6)
      for j in 0..<m.regularizedWidth: near(m.regularizedCoefficients[j],c["weights"][j].getFloat,2e-7,2e-7)
      compare(m.regularizedPredict(q),c["pred"],atol=5e-6,rtol=5e-6)
      compare(m.regularizedPredict(sq),c["pred"],atol=5e-6,rtol=5e-6)
      let restored=decodeClassicModel(encodeClassicModel(m),RegularizedRegression)
      check(encodeClassicModel(restored)==encodeClassicModel(m),"weighted regression codec")
      compare(restored.regularizedPredict(sq),c["pred"],atol=5e-6,rtol=5e-6)
  else:
    let a=fitRegularizedLogistic(x,y,mass,alpha,ratio,intercept,maxIterations=10000,tolerance=1e-7)
    let b=fitRegularizedLogistic(sx,y,alpha,ratio,intercept,maxIterations=10000,tolerance=1e-7,sampleWeight=mass)
    for m in [a,b]:
      check(m.regularizedLogisticConverged,"weighted logistic KKT")
      check(m.regularizedLogisticClasses==ints(c["classes"]),"weighted logistic class ids")
      near(m.regularizedLogisticObjective,c["objective"].getFloat,2e-10,2e-9)
      let w=m.regularizedLogisticCoefficients
      for i in 0..<w.shape[0]:
        for j in 0..<w.shape[1]: near(w.basePtr[i*w.shape[1]+j],c["coef"][i][j].getFloat,3e-6,3e-6)
      compare(m.predictRegularizedLogisticProba(q),c["prob"],atol=5e-6,rtol=5e-6)
      compare(m.predictRegularizedLogisticProba(sq),c["prob"],atol=5e-6,rtol=5e-6)
      compare(m.predictRegularizedLogistic(sq),c["pred"])
      let restored=decodeClassicModel(encodeClassicModel(m),RegularizedLogistic)
      check(encodeClassicModel(restored)==encodeClassicModel(m),"weighted logistic codec")
      compare(restored.predictRegularizedLogisticProba(sq),c["prob"],atol=5e-6,rtol=5e-6)

proc weightedReliability(r:WeightedReliabilityReport;j:JsonNode) =
  near(r.ece,j["ece"].getFloat,1e-10,1e-10)
  near(r.mce,j["mce"].getFloat,1e-10,1e-10)
  check(r.bins.len==j["bins"].len,"weighted reliability bin count")
  for i,b in r.bins:
    let v=j["bins"][i]
    check(b.count==v[0].getInt,"raw observations")
    near(b.mass,v[1].getFloat,1e-10,1e-10)
    near(b.meanConfidence,v[2].getFloat,1e-10,1e-10)
    near(b.accuracy,v[3].getFloat,1e-10,1e-10)

proc weightedEvaluationCase(c:JsonNode) =
  let y=tensor(c["y"]); let w=tensor(c["w"])
  case c["kind"].getStr
  of "regression":
    let p=tensor(c["p"])
    near(weightedMeanAbsoluteError(p,y,w),c["mae"].getFloat,1e-10,1e-10)
    near(weightedMeanSquaredError(p,y,w),c["mse"].getFloat,1e-10,1e-10)
    near(weightedRootMeanSquaredError(p,y,w),sqrt(c["mse"].getFloat),1e-10,1e-10)
  of "binary":
    let p=tensor(c["p"])
    ranking(weightedBinaryRanking(p,y,w),c["ranking"])
    near(weightedBinaryLogLoss(p,y,w),c["logloss"].getFloat,1e-10,1e-10)
    weightedReliability(weightedBinaryReliability(p,y,w,bins=5),c["reliability"])
  of "multiclass":
    let p=tensor(c["p"]); let pred=tensor(c["pred"]); let ids=ints(c["order"])
    let r=weightedClassificationReport(pred,y,ids,w)
    near(r.accuracy,c["acc"].getFloat)
    near(r.balancedAccuracy,c["balanced"].getFloat)
    near(weightedBalancedAccuracy(pred,y,w),r.balancedAccuracy)
    near(weightedLabelAccuracy(pred,y,w),r.accuracy)
    scores(r.macroAverage,c["macro"]); scores(r.weightedAverage,c["weighted"])
    for i,e in r.classes:
      near(e.support,c["report"][i][3].getFloat)
      scores(e.scores,c["report"][i])
      for j in 0..<ids.len: near(r.confusion.basePtr[i*ids.len+j],c["confusion"][i][j].getFloat)
    let pr=weightedMulticlassProbabilityReport(p,y,ids,w)
    near(pr.logLoss,c["logloss"].getFloat,1e-10,1e-10)
    near(pr.brierScore,c["brier"].getFloat,1e-10,1e-10)
    near(pr.accuracy,r.accuracy)
    near(weightedTopKAccuracy(p,y,ids,w,2),c["top2"].getFloat)
    near(weightedMulticlassLogitNll(tensor(c["logits"]),y,ids,w),c["nll"].getFloat,1e-10,1e-10)
    let rank=weightedMulticlassRanking(p,y,ids,w)
    for i,e in rank.classes: ranking(e.scores,c["ranking"][i])
    ranking(rank.macroAverage.scores,c["macroRanking"])
    ranking(rank.weightedAverage.scores,c["weightedRanking"])
    ranking(rank.microAverage,c["micro"])
    weightedReliability(weightedMulticlassReliability(p,y,ids,w,bins=5),c["reliability"])
  of "pipeline":
    let x=tensor(c["x"]); let q=tensor(c["q"])
    let s=fitStandardizeMatrix(x,w)
    for j in 0..<x.shape[1]:
      near(s.mean.basePtr[j],c["mean"][j].getFloat,1e-5,1e-7)
      near(s.std.basePtr[j],c["scale"][j].getFloat,1e-6,1e-6)
    let spec=persistentWeightedPipeline([standardizeStep()],
      persistentWeightedElasticNetEstimator(alpha=c["alpha"].getFloat,l1Ratio=c["ratio"].getFloat,tolerance=1e-9))
    let fitted=fitWeightedPipeline(spec,x,y,w)
    let restored=decodeClassicModel(encodeClassicModel(fitted),FittedPipeline)
    check(encodeClassicModel(restored)==encodeClassicModel(fitted),"weighted pipeline codec")
    compare(fitted.predict(q),c["pred"],atol=5e-6,rtol=5e-6)
    compare(restored.predict(q),c["pred"],atol=5e-6,rtol=5e-6)
    var fs:seq[FoldIndices]
    for f in c["folds"]: fs.add(FoldIndices(train:ints(f["train"]),test:ints(f["test"])))
    let evaluation=crossValidateWeightedPipeline(spec,x,y,w,fs,weightedMeanAbsoluteError)
    for i,v in evaluation.foldScores:
      near(v,c["scores"][i].getFloat,5e-6,5e-6)
      near(evaluation.foldWeights[i],c["masses"][i].getFloat)
    near(evaluation.massWeightedMean,c["massMean"].getFloat,5e-6,5e-6)
    let oof=weightedOutOfFoldPredict(spec,x,y,w,fs)
    compare(oof.predictions,c["oof"],atol=5e-6,rtol=5e-6)
    compare(oof.sampleWeight,c["w"])
  else: check(false,"unknown weighted evaluation kind")

proc sparseWorkflowCase(c:JsonNode) =
  let x=toCSR(tensor(c["x"]))
  case c["kind"].getStr
  of "transform":
    let w=tensor(c["w"])
    let variance=sparseColumnVariances(x,w)
    let scale=fitSparseStandardize(x,w); let ma=fitSparseMaxAbs(x,w)
    for i,v in variance:
      near(v,c["var"][i].getFloat,1e-9,1e-8)
      near(scale.sparseScales[i],c["scale"][i].getFloat,1e-9,1e-8)
      near(ma.sparseScales[i],c["maxabs"][i].getFloat,1e-9,1e-8)
    compare(toDense(applySparseScale(scale,x)),c["standardized"])
    compare(toDense(applySparseScale(ma,x)),c["maxscaled"])
    compare(toDense(normalizeCsrRows(x,crnL1)),c["l1"])
    compare(toDense(normalizeCsrRows(x,crnL2)),c["l2"])
    compare(toDense(normalizeCsrRows(x,crnMax)),c["linf"])
    let selection=fitSparseVarianceSelector(x,w,maxFeatures=min(3,x.cols))
    check(selection.selectedSparseFeatures==ints(c["selected"]),"CSR variance selector order")
    compare(toDense(applySparseSelection(selection,x)),c["selectedX"])
  of "regression":
    let y=tensor(c["y"]); let w=tensor(c["w"]); let q=toCSR(tensor(c["q"]))
    let spec=sparsePipeline([sparseStandardizeStep()],sparseElasticNetEstimator(
      alpha=c["alpha"].getFloat,l1Ratio=c["ratio"].getFloat,tolerance=1e-9))
    let fitted=fitSparsePipeline(spec,x,y,w)
    let restored=decodeClassicModel(encodeClassicModel(fitted),FittedSparsePipeline)
    check(encodeClassicModel(restored)==encodeClassicModel(fitted),"CSR pipeline codec")
    compare(fitted.predict(q),c["pred"],atol=5e-6,rtol=5e-6)
    compare(restored.predict(q),c["pred"],atol=5e-6,rtol=5e-6)
    check(fitted.transformSparseFeatures(q).nnz<=q.nnz,"no feature densification")
    var fs:seq[FoldIndices]
    for f in c["folds"]: fs.add(FoldIndices(train:ints(f["train"]),test:ints(f["test"])))
    let cv=evaluateSparsePipelineSplits(spec,x,y,fs,weightedMeanAbsoluteError,w)
    for i,v in cv.foldScores:
      near(v,c["scores"][i].getFloat,5e-6,5e-6)
      near(cv.foldWeights[i],c["masses"][i].getFloat)
    near(cv.massWeightedMean,c["massMean"].getFloat,5e-6,5e-6)
    let oof=sparseOutOfFoldPredict(spec,x,y,fs,w)
    compare(oof.predictions,c["oof"],atol=5e-6,rtol=5e-6)
    compare(oof.sampleWeight,c["w"])
  of "logistic":
    let y=tensor(c["y"]); let w=tensor(c["w"]); let q=toCSR(tensor(c["q"]))
    let ids=ints(c["classes"])
    for prob in [false,true]:
      let spec=sparsePipeline([sparseMaxAbsStep()],sparseRegularizedLogisticEstimator(
        alpha=c["alpha"].getFloat,l1Ratio=c["ratio"].getFloat,probabilities=prob,
        classOrder=ids,maxIterations=10000,tolerance=1e-8))
      let fitted=fitSparsePipeline(spec,x,y,w)
      let restored=decodeClassicModel(encodeClassicModel(fitted),FittedSparsePipeline)
      let expected=if prob: c["prob"] else: c["pred"]
      compare(fitted.predict(q),expected,atol=6e-6,rtol=6e-6)
      compare(restored.predict(q),expected,atol=6e-6,rtol=6e-6)
  of "nb":
    let y=tensor(c["y"]); let q=toCSR(tensor(c["q"])); let ids=ints(c["classes"])
    for prob in [false,true]:
      for e in [sparseMultinomialNBEstimator(alpha=c["alpha"].getFloat,probabilities=prob,classOrder=ids),
          sparseIncrementalMultinomialNBEstimator(alpha=c["alpha"].getFloat,probabilities=prob,classOrder=ids)]:
        let spec=sparsePipeline([sparseNormalizeStep()],e)
        let fitted=fitSparsePipeline(spec,x,y)
        let restored=decodeClassicModel(encodeClassicModel(fitted),FittedSparsePipeline)
        let expected=if prob: c["prob"] else: c["pred"]
        compare(fitted.predict(q),expected,atol=5e-6,rtol=5e-6)
        compare(restored.predict(q),expected,atol=5e-6,rtol=5e-6)
  else: check(false,"unknown sparse workflow kind")

proc weightedEnsembleCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let w=tensor(c["w"]); let q=tensor(c["q"])
  let depth=c["depth"].getInt
  case c["kind"].getStr
  of "classification","regression":
    let kind=if c["kind"].getStr=="classification": tkClassify else: tkRegress
    let m=fitDecisionTree(x,y,kind,maxDepth=depth,sampleWeight=w)
    compare(predictTree(m,q),c["pred"])
    let restored=decodeClassicModel(encodeClassicModel(m),DecisionTree)
    compare(predictTree(restored,q),c["pred"])
  of "boost_regression":
    let m=fitGradientBoostRegressor(x,y,nEstimators=c["steps"].getInt,maxDepth=depth,
      learningRate=c["rate"].getFloat,sampleWeight=w)
    compare(predictGradientBoostRegressor(m,q),c["pred"])
    let h=lossHistory(m)
    check(h.len==c["history"].len,"weighted history length")
    for i,v in h: near(v,c["history"][i].getFloat,2e-6,2e-6)
    compare(predictGradientBoostRegressor(decodeClassicModel(encodeClassicModel(m),GradientBoostRegressor),q),c["pred"])
  of "boost_classification":
    let m=fitGradientBoostClassifier(x,y,nEstimators=c["steps"].getInt,maxDepth=depth,
      learningRate=c["rate"].getFloat,sampleWeight=w)
    check(classes(m)==ints(c["classes"]),"positive-mass class order")
    compare(predictGradientBoostClassifier(m,q),c["pred"])
    compare(predictGradientBoostProba(m,q),c["prob"])
    let h=lossHistory(m)
    check(h.len==c["history"].len,"weighted history length")
    for i,v in h: near(v,c["history"][i].getFloat,2e-6,2e-6)
    compare(predictGradientBoostProba(decodeClassicModel(encodeClassicModel(m),GradientBoostClassifier),q),c["prob"])
  else: check(false,"unknown weighted ensemble kind")

proc weightedNBSVMCase(c:JsonNode) =
  let x=tensor(c["x"]); let y=tensor(c["y"]); let w=tensor(c["w"]); let q=tensor(c["q"])
  let ids=ints(c["classes"])
  case c["kind"].getStr
  of "gaussian":
    let smoothing=Scalar(c["smoothing"].getFloat)
    let m=fitGaussianNB(x,y,w,smoothing)
    check(m.classes==ids,"weighted Gaussian class order")
    compare(m.mean,c["mean"],atol=0,rtol=0)
    compare(m.varr,c["var"],atol=2e-6,rtol=2e-6)
    for k,v in m.logPrior: near(v,c["prior"][k].getFloat,1e-12,1e-12)
    compare(m.predictGaussianNB(q),c["pred"],atol=0,rtol=0)
    compare(m.predictGaussianProba(q),c["prob"])
    let spec=persistentWeightedPipeline([],persistentWeightedGaussianNBEstimator(smoothing=smoothing,
      probabilities=true,classOrder=ids))
    let fitted=fitWeightedPipeline(spec,x,y,w)
    compare(decodeClassicModel(encodeClassicModel(fitted),FittedPipeline).predict(q),c["prob"])
    compare(decodeClassicModel(encodeClassicModel(m),GaussianNB).predictGaussianProba(q),c["prob"])
  of "multinomial":
    let alpha=c["alpha"].getFloat
    let m=fitMultinomialNB(x,y,w,alpha)
    let sp=fitMultinomialNB(toCSR(x),y,w,alpha)
    check(m.classes==ids and sp.classes==ids,"weighted multinomial class order")
    check(encodeClassicModel(m)==encodeClassicModel(sp),"multinomial dense/CSR fitted parity")
    compare(m.predictMultinomialNB(q),c["pred"],atol=0,rtol=0)
    compare(sp.predictMultinomialProba(toCSR(q)),c["prob"])
    let spec=sparsePipeline([],sparseMultinomialNBEstimator(alpha=alpha,probabilities=true,classOrder=ids))
    let fitted=fitSparsePipeline(spec,toCSR(x),y,w)
    compare(decodeClassicModel(encodeClassicModel(fitted),FittedSparsePipeline).predict(toCSR(q)),c["prob"])
    let dense=persistentWeightedPipeline([],persistentWeightedMultinomialNBEstimator(alpha=alpha,probabilities=true,classOrder=ids))
    compare(decodeClassicModel(encodeClassicModel(fitWeightedPipeline(dense,x,y,w)),FittedPipeline).predict(q),c["prob"])
  of "linear_svm":
    let cost=c["cost"].getFloat; let bias=c["bias"].getFloat
    let m=fitLinearSVM(x,y,w,cost=cost,biasScale=bias,tol=1e-10,maxEpochs=30000)
    let sp=fitLinearSVM(toCSR(x),y,w,cost=cost,biasScale=bias,tol=1e-10,maxEpochs=30000)
    check(m.classes==ids and sp.classes==ids,"weighted linear SVM class order")
    check(c["reference_kkt"].getFloat<1e-10,"independent KKT certificate")
    for d in m.svmDiagnostics: check(d.converged and d.maxViolation<=1e-10,"weighted linear convergence")
    for d in sp.svmDiagnostics: check(d.converged and d.maxViolation<=1e-10,"weighted CSR convergence")
    compare(m.decisionLinearSVM(q),c["margin"],atol=2e-6,rtol=2e-6)
    compare(sp.decisionLinearSVM(toCSR(q)),c["margin"],atol=2e-6,rtol=2e-6)
    compare(m.predictLinearSVM(q),c["pred"],atol=0,rtol=0)
    compare(decodeClassicModel(encodeClassicModel(m),LinearSVM).decisionLinearSVM(q),c["margin"])
    let spec=sparsePipeline([],sparseLinearSVMEstimator(cost=cost,biasScale=bias,tol=1e-9,maxEpochs=30000))
    let fitted=fitSparsePipeline(spec,toCSR(x),y,w)
    compare(decodeClassicModel(encodeClassicModel(fitted),FittedSparsePipeline).predict(toCSR(q)),c["pred"],atol=0,rtol=0)
  of "kernel_svm":
    let m=fitKernelSVM(x,y,w,cost=c["cost"].getFloat,gamma=c["gamma"].getFloat,
      biasScale=c["bias"].getFloat,tol=1e-10,maxEpochs=30000)
    check(m.classes==ids,"weighted RBF SVM class order")
    check(c["reference_kkt"].getFloat<1e-10,"independent KKT certificate")
    for d in m.svmDiagnostics: check(d.converged and d.maxViolation<=1e-10,"weighted RBF convergence")
    check(m.supportCount==c["support"].getInt,"union of positive support vectors")
    compare(m.decisionKernelSVM(q),c["margin"],atol=2e-6,rtol=2e-6)
    compare(m.predictKernelSVM(q),c["pred"],atol=0,rtol=0)
    compare(decodeClassicModel(encodeClassicModel(m),KernelSVM).decisionKernelSVM(q),c["margin"])
  else: check(false,"unknown weighted NB/SVM kind")

proc weightedIncrementalCase(c:JsonNode) =
  let x=tensor(c["x"]); let w=tensor(c["w"]); let q=tensor(c["q"])
  let n=x.shape[0]; let d=x.shape[1]; let kind=c["kind"].getStr
  if kind=="standardizer":
    var seqModel=newWeightedIncrementalStandardizer(d)
    var merged=newWeightedIncrementalStandardizer(d)
    for start in countup(0,n-1,2):
      let stop=min(n,start+2)
      let xx=x.slice(0,start,stop); let ww=w.slice(0,start,stop)
      seqModel.partialFitStandardizer(xx,ww)
      seqModel=decodeClassicModel(encodeClassicModel(seqModel),WeightedIncrementalStandardizer)
      var shard=newWeightedIncrementalStandardizer(d)
      shard.partialFitStandardizer(xx,ww)
      # Alternate merge orientation to exercise either dominant anchor.
      shard.mergeStandardizers(merged)
      merged=shard
    for m in [seqModel,merged,fitWeightedIncrementalStandardizer(x,w,batchSize=3)]:
      check(m.incrementalSampleCount==c["count"].getInt,"positive row count")
      near(m.incrementalMass,c["mass"].getFloat,0,1e-13)
      for j in 0..<d:
        near(m.incrementalMean[j],c["mean"][j].getFloat,1e-12,1e-14)
        near(m.incrementalVariance[j],c["var"][j].getFloat,1e-30,1e-8)
      compare(m.incrementalStandardize(q),c["transformed"])
  else:
    let y=tensor(c["y"]); let ids=ints(c["classes"])
    if kind=="gaussian":
      let smooth=c["smoothing"].getFloat
      var seqModel=newWeightedIncrementalGaussianNB(d,ids,smooth)
      var merged=newWeightedIncrementalGaussianNB(d,ids,smooth)
      for start in countup(0,n-1,2):
        let stop=min(n,start+2)
        let xx=x.slice(0,start,stop); let yy=y.slice(0,start,stop); let ww=w.slice(0,start,stop)
        seqModel.partialFitGaussianNB(xx,yy,ww)
        seqModel=decodeClassicModel(encodeClassicModel(seqModel),WeightedIncrementalGaussianNB)
        var shard=newWeightedIncrementalGaussianNB(d,ids,smooth)
        shard.partialFitGaussianNB(xx,yy,ww)
        shard.mergeGaussianNB(merged)
        merged=shard
      for m in [seqModel,merged,fitWeightedIncrementalGaussianNB(x,y,w,batchSize=3,smoothing=smooth)]:
        check(m.incrementalClasses==ids and m.incrementalCounts==ints(c["count"]),"weighted Gaussian count and order")
        for i in 0..<ids.len:
          near(m.incrementalClassMasses[i],c["mass"][i].getFloat,0,1e-13)
          for j in 0..<d:
            near(m.incrementalGaussianMeans[i,j],c["mean"][i][j].getFloat,1e-12,1e-14)
            near(m.incrementalGaussianVariances[i,j],c["var"][i][j].getFloat,1e-30,1e-8)
        compare(m.predictIncrementalGaussianProba(q),c["prob"])
        compare(m.predictIncrementalGaussianNB(q),c["pred"],atol=0,rtol=0)
      let spec=persistentWeightedPipeline([],persistentWeightedIncrementalGaussianNBEstimator(batchSize=2,smoothing=smooth,probabilities=true,classOrder=ids))
      compare(decodeClassicModel(encodeClassicModel(fitWeightedPipeline(spec,x,y,w)),FittedPipeline).predict(q),c["prob"])
    elif kind=="multinomial":
      let alpha=c["alpha"].getFloat
      var seqModel=newWeightedIncrementalMultinomialNB(d,ids,alpha)
      var merged=newWeightedIncrementalMultinomialNB(d,ids,alpha)
      for start in countup(0,n-1,2):
        let stop=min(n,start+2)
        let xx=x.slice(0,start,stop); let yy=y.slice(0,start,stop); let ww=w.slice(0,start,stop)
        seqModel.partialFitMultinomialNB(xx,yy,ww)
        seqModel=decodeClassicModel(encodeClassicModel(seqModel),WeightedIncrementalMultinomialNB)
        var shard=newWeightedIncrementalMultinomialNB(d,ids,alpha)
        shard.partialFitMultinomialNB(toCSR(xx),yy,ww)
        shard.mergeMultinomialNB(merged)
        merged=shard
      for m in [seqModel,merged,fitWeightedIncrementalMultinomialNB(x,y,w,batchSize=3,alpha=alpha),
                fitWeightedIncrementalMultinomialNB(toCSR(x),y,w,alpha=alpha)]:
        check(m.incrementalClasses==ids and m.incrementalCounts==ints(c["count"]),"weighted multinomial count and order")
        for i in 0..<ids.len:
          near(m.incrementalClassMasses[i],c["mass"][i].getFloat,0,1e-13)
          for j in 0..<d: near(m.incrementalFeatureCounts[i,j],c["feature"][i][j].getFloat,1e-12,1e-12)
        compare(m.predictIncrementalMultinomialProba(q),c["prob"])
        compare(m.predictIncrementalMultinomialProba(toCSR(q)),c["prob"])
        compare(m.predictIncrementalMultinomialNB(q),c["pred"],atol=0,rtol=0)
      let spec=sparsePipeline([],sparseIncrementalMultinomialNBEstimator(alpha=alpha,probabilities=true,classOrder=ids))
      compare(decodeClassicModel(encodeClassicModel(fitSparsePipeline(spec,toCSR(x),y,w)),FittedSparsePipeline).predict(toCSR(q)),c["prob"])
    else: check(false,"unknown weighted incremental kind")

proc weightedNeighborsCase(c:JsonNode) =
  let x=tensor(c["x"]); let w=tensor(c["w"])
  if c["kind"].getStr=="knn":
    let y=tensor(c["y"]); let q=tensor(c["q"]); let k=c["k"].getInt
    let classification=c["classification"].getBool
    let m=fitWeightedKNN(x,y,w,k,classification)
    let restored=decodeClassicModel(encodeClassicModel(m),WeightedKNN)
    let ids=ints(c["ids"])
    for model in [m,restored]:
      check(model.weightedKNNClasses==ids,"weighted KNN class order")
      compare(model.predictWeightedKNN(q),c["pred"])
      if classification: compare(model.predictWeightedKNNProba(q),c["prob"])
    if classification and ids.len>=2:
      let spec=persistentWeightedPipeline([],persistentWeightedKNNEstimator(k,probabilities=true,classOrder=ids))
      compare(decodeClassicModel(encodeClassicModel(fitWeightedPipeline(spec,x,y,w)),FittedPipeline).predict(q),c["prob"])
    else:
      let spec=persistentWeightedPipeline([],persistentWeightedKNNEstimator(k,classify=classification))
      compare(decodeClassicModel(encodeClassicModel(fitWeightedPipeline(spec,x,y,w)),FittedPipeline).predict(q),c["pred"])
  elif c["kind"].getStr=="kmeans":
    let init=tensor(c["init"])
    let m=fitWeightedKMeans(x,w,init.shape[0],iters=c["iters"].getInt,initialCenters=init)
    let restored=decodeClassicModel(encodeClassicModel(m),WeightedKMeans)
    for model in [m,restored]:
      let centers=model.weightedKMeansCenters
      check(centers.shape==init.shape,"weighted KMeans center shape")
      for i in 0..<centers.shape[0]:
        near(model.weightedKMeansMasses[i],c["masses"][i].getFloat,0,1e-14)
        for j in 0..<centers.shape[1]:
          near(centers[i,j],c["centers"][i][j].getFloat,1e-8,1e-14)
      near(model.weightedKMeansInertia,c["inertia"].getFloat,1e-8,1e-12)
      check(model.weightedKMeansConverged==c["converged"].getBool,"weighted KMeans convergence")
      check(model.weightedKMeansIterations==c["iterations"].getInt,"weighted KMeans update count")
      check(model.predictWeightedKMeans(x)==ints(c["pred"]),"weighted KMeans assignments")
  else: check(false,"unknown weighted neighbors kind")

proc weightedOnlineCase(c:JsonNode) =
  let x=tensor(c["x"]); let w=tensor(c["w"]); let q=tensor(c["q"])
  let batch=c["batch"].getInt; let epochs=c["epochs"].getInt
  let d=x.shape[1]; let n=x.shape[0]
  var step=0
  if c["kind"].getStr=="linear":
    let y=tensor(c["y"]); let ids=ints(c["classes"])
    let rate=c["rate"].getFloat; let l2=c["l2"].getFloat; let decay=c["decay"].getFloat
    var m=if ids.len==0: newWeightedOnlineRegressor(d,rate,l2,decay)
          else: newWeightedOnlineClassifier(d,ids,rate,l2,decay)
    var sparse=m
    var stream=newIncrementalPipeline(m)
    for e in 0..<epochs:
      for start in countup(0,n-1,batch):
        let stop=min(start+batch,n)
        let xx=x.slice(0,start,stop); let yy=y.slice(0,start,stop); let ww=w.slice(0,start,stop)
        let prior=encodeClassicModel(m)
        var resumed=decodeClassicModel(prior,WeightedOnlineLinear)
        m.partialFitOnline(xx,yy,ww); resumed.partialFitOnline(xx,yy,ww)
        check(encodeClassicModel(m)==encodeClassicModel(resumed),"weighted online exact resume")
        sparse.partialFitOnline(toCSR(xx),yy,ww)
        check(encodeClassicModel(sparse)==encodeClassicModel(m),"CSR weighted online snapshot")
        stream.partialFitIncrementalPipeline(toCSR(xx),yy,ww)
        let pipelineState=encodeClassicModel(stream)
        stream=decodeClassicModel(pipelineState,IncrementalPipeline)
        check(encodeClassicModel(stream)==pipelineState,"incremental pipeline exact round trip")
        check(stream.pipelineSampleCount==m.onlineSampleCount and stream.pipelineMass==m.onlineMass,"incremental pipeline counters")
        let refStep=c["snapshots"][step]; inc step
        let actual=m.onlineWeights
        check(m.onlineUpdates==refStep["updates"].getInt and m.onlineSampleCount==refStep["count"].getInt,"weighted online counters")
        near(m.onlineMass,refStep["mass"].getFloat,0,1e-14)
        for i in 0..<actual.shape[0]:
          for j in 0..<actual.shape[1]:
            near(actual[i,j],refStep["weights"][i][j].getFloat,1e-11,1e-11)
        m=resumed
    compare(m.onlinePredict(q),c["pred"])
    compare(stream.predict(toCSR(q)),c["pred"])
    if ids.len>0:
      compare(m.onlineProbabilities(q),c["prob"])
      compare(stream.incrementalPipelineProbabilities(toCSR(q)),c["prob"])
    let fitted=if ids.len==0: fitWeightedOnlineRegressor(x,y,w,batch,epochs,rate,l2,decay)
               else: fitWeightedOnlineClassifier(x,y,w,ids,batch,epochs,rate,l2,decay)
    check(encodeClassicModel(fitted)==encodeClassicModel(m),"weighted online fit and partial fit agree")
    let csrFit=if ids.len==0: fitWeightedOnlineRegressor(toCSR(x),y,w,batch,epochs,rate,l2,decay)
               else: fitWeightedOnlineClassifier(toCSR(x),y,w,ids,batch,epochs,rate,l2,decay)
    check(encodeClassicModel(csrFit)==encodeClassicModel(m),"CSR weighted online fit")
    compare(csrFit.onlinePredict(toCSR(q)),c["pred"])
    if ids.len>0: compare(csrFit.onlineProbabilities(toCSR(q)),c["prob"])
    let spec=if ids.len==0:
      persistentWeightedPipeline([],persistentWeightedOnlineRegressorEstimator(batch,epochs,rate,l2,decay))
      else:
        persistentWeightedPipeline([],persistentWeightedOnlineClassifierEstimator(ids,batch,epochs,rate,l2,decay,probabilities=true))
    let pipeline=decodeClassicModel(encodeClassicModel(fitWeightedPipeline(spec,x,y,w)),FittedPipeline)
    compare(pipeline.predict(q),if ids.len==0: c["pred"] else: c["prob"])
  elif c["kind"].getStr=="cluster":
    let init=tensor(c["initial"])
    var m=newWeightedMiniBatchKMeans(init)
    var sparse=m
    var stream=newIncrementalPipeline(m)
    for e in 0..<epochs:
      for start in countup(0,n-1,batch):
        let stop=min(start+batch,n)
        let xx=x.slice(0,start,stop); let ww=w.slice(0,start,stop)
        var resumed=decodeClassicModel(encodeClassicModel(m),WeightedMiniBatchKMeans)
        m.partialFitMiniBatchKMeans(xx,ww); resumed.partialFitMiniBatchKMeans(xx,ww)
        check(encodeClassicModel(m)==encodeClassicModel(resumed),"weighted mini-batch exact resume")
        sparse.partialFitMiniBatchKMeans(toCSR(xx),ww)
        check(encodeClassicModel(sparse)==encodeClassicModel(m),"CSR weighted mini-batch snapshot")
        stream.partialFitIncrementalPipeline(toCSR(xx),ww)
        let pipelineState=encodeClassicModel(stream)
        stream=decodeClassicModel(pipelineState,IncrementalPipeline)
        check(encodeClassicModel(stream)==pipelineState,"incremental cluster pipeline round trip")
        check(stream.pipelineSampleCount==m.miniBatchSampleCount and stream.pipelineMass==m.miniBatchMass,"incremental cluster pipeline counters")
        let refStep=c["snapshots"][step]; inc step
        let actual=m.miniBatchCenters
        check(m.miniBatchCounts==ints(refStep["counts"]),"weighted mini-batch counts")
        check(m.miniBatchUpdates==refStep["updates"].getInt and m.miniBatchSampleCount==refStep["count"].getInt,
          "weighted mini-batch counters")
        for i in 0..<actual.shape[0]:
          near(m.miniBatchMasses[i],refStep["masses"][i].getFloat,0,1e-14)
          for j in 0..<actual.shape[1]:
            near(actual[i,j],refStep["centers"][i][j].getFloat,1e-8,1e-14)
        m=resumed
    check(m.predictMiniBatchKMeans(q)==ints(c["pred"]),"weighted mini-batch predictions")
    near(m.miniBatchInertia(q,tensor(c["qw"])),c["inertia"].getFloat,1e-8,1e-12)
    check(sparse.predictMiniBatchKMeans(toCSR(q))==ints(c["pred"]),"CSR weighted mini-batch predictions")
    check(stream.predictIncrementalClusters(toCSR(q))==ints(c["pred"]),"incremental cluster pipeline predictions")
    near(stream.incrementalPipelineInertia(toCSR(q),tensor(c["qw"])),c["inertia"].getFloat,1e-8,1e-12)
    near(sparse.miniBatchInertia(toCSR(q),tensor(c["qw"])),c["inertia"].getFloat,1e-8,1e-12)
  else: check(false,"unknown weighted online kind")
  check(step==c["snapshots"].len,"weighted online expected batch count")

let category=if paramCount()==0: "all" else: paramStr(1)
check(category in ["all","evaluation","numerics","estimators","neural","clustering","anomaly_selection","projections","multivariate_selection","scalable_projections","online_learning","regularized_regression","incremental_statistics","regularized_logistic","weighted_linear","weighted_evaluation","sparse_workflows","weighted_ensembles","weighted_nb_svm","weighted_incremental","weighted_neighbors","weighted_online_learning"],"unknown campaign category")
for ctxSpec in [(1,backendScalar),(4,backendScalar),(4,backendAuto)]:
  let (threads,backend)=ctxSpec
  let ctx=newExecutionContext(threads=threads,backend=backend,deterministic=true)
  withContext(ctx):
    for name in ["evaluation","numerics","estimators","neural","clustering","anomaly_selection","projections","multivariate_selection","scalable_projections","online_learning","regularized_regression","incremental_statistics","regularized_logistic","weighted_linear","weighted_evaluation","sparse_workflows","weighted_ensembles","weighted_nb_svm","weighted_incremental","weighted_neighbors","weighted_online_learning"]:
      if category!="all" and category!=name: continue
      let fixture=parseFile(fixtureDir/name & ".json")
      check(fixture["schema"].getInt==1,"unsupported fixture schema")
      for c in fixture["cases"]:
        location=name & "/" & c["name"].getStr & "/" & $threads & "/" & $backend
        if proofCases:
          caseActive=true
          caseStart=assertions
          caseComparisons=0
          maxAbsError=0
          maxToleranceRatio=0
        case name
        of "evaluation": evalCase(c)
        of "numerics": numericCase(c)
        of "estimators": estimatorCase(c)
        of "neural": neuralCase(c)
        of "clustering": clusteringCase(c)
        of "anomaly_selection": anomalySelectionCase(c)
        of "projections": projectionCase(c)
        of "multivariate_selection": multivariateCase(c)
        of "scalable_projections": scalableCase(c)
        of "online_learning": onlineCase(c)
        of "regularized_regression": regularizedCase(c)
        of "incremental_statistics": incrementalCase(c)
        of "regularized_logistic": regularizedLogisticCase(c)
        of "weighted_linear": weightedLinearCase(c)
        of "weighted_evaluation": weightedEvaluationCase(c)
        of "sparse_workflows": sparseWorkflowCase(c)
        of "weighted_ensembles": weightedEnsembleCase(c)
        of "weighted_nb_svm": weightedNBSVMCase(c)
        of "weighted_incremental": weightedIncrementalCase(c)
        of "weighted_neighbors": weightedNeighborsCase(c)
        of "weighted_online_learning": weightedOnlineCase(c)
        else: discard
        finishProofCase("passed")
        echo "PASS ",location
  shutdown(ctx)
if proofCases:
  caseFile.close()
  writeFile(proofDir / "2" / "oracle-total.json",$(%*{"schema":1,"checks":assertions}))
if proofComparisons: comparisonFile.close()
echo "Independent oracle checks: ",assertions
