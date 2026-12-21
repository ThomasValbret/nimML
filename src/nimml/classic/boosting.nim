## First-order gradient boosting of CART regression trees.
## Squared error / multinomial cross entropy; classification uses one
## residual tree per class and stage (probabilities frozen before updates).
import std/[math,algorithm,tables]
import ../core/[alloc,tensor]
import ../data/[class_labels,rng,sample_weights]
import ../parallel/pool
import ./tree
import ./persist_codec

type
  GradientBoostRegressor* = ref object
    width,depth:int
    rate,initial:float64
    trees:seq[DecisionTree]
    history:seq[float64]
  GradientBoostClassifier* = ref object
    width,depth:int
    rate:float64
    ids:seq[int]
    initial:seq[float64]
    trees:seq[DecisionTree]
    history:seq[float64]

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc score(v:float64):Scalar =
  if not finite(v) or abs(v)>3.4028234663852886e38:
    raise newException(ValueError,"boosting arithmetic outside Float32")
  Scalar(v)
proc features(x:Tensor;training:bool):Tensor =
  if x==nil or x.shape.len!=2 or x.shape[1]<=0 or (training and x.shape[0]<=0):
    raise newException(ValueError,"boosting requires a feature matrix")
  result=x.contiguous
  for i in 0..<result.numel:
    if not finite(float64(result.basePtr[i])): raise newException(ValueError,"nonfinite boosting features")
proc targets(y:Tensor;n:int):Tensor =
  if y==nil or y.shape.len notin [1,2] or y.shape[0]!=n or (y.shape.len==2 and y.shape[1]!=1):
    raise newException(ValueError,"boosting requires one target per observation")
  result=y.contiguous
  for i in 0..<n:
    if not finite(float64(result.basePtr[i])): raise newException(ValueError,"nonfinite boosting target")
proc validate(nEstimators,maxDepth,minSamples,maxFeatures,width:int;rate:float64) =
  if nEstimators<0 or maxDepth<0 or maxDepth>MaxTreeDepth or minSamples<1 or
     maxFeatures<0 or maxFeatures>width or not finite(rate) or rate<=0 or rate>1:
    raise newException(ValueError,"invalid gradient boosting configuration")
proc lossHistory*(m:GradientBoostRegressor):seq[float64] =
  if m==nil: raise newException(ValueError,"unfitted boosting model")
  for v in m.history: result.add(v)
proc lossHistory*(m:GradientBoostClassifier):seq[float64] =
  if m==nil: raise newException(ValueError,"unfitted boosting model")
  for v in m.history: result.add(v)
proc classes*(m:GradientBoostClassifier):seq[int] =
  if m==nil: raise newException(ValueError,"unfitted boosting model")
  for v in m.ids: result.add(v)

proc squaredLoss(y:Tensor;pred:TensorOf[float64];mass:seq[float64]):float64 =
  for i in 0..<y.numel:
    if mass.len>0 and mass[i]==0: continue
    let e=float64(y.basePtr[i])-pred.basePtr[i]
    if mass.len==0: result+=e*e/float64(y.numel)
    else: result+=e*e*mass[i]

proc fitGradientBoostRegressor*(raw,y:Tensor;nEstimators=50;maxDepth=3;minSamples=2;
                               learningRate=0.1;maxFeatures=0;rng:Rng=nil;sampleWeight:Tensor):GradientBoostRegressor =
  let x=features(raw,true); let n=x.shape[0]; let d=x.shape[1]
  let y=targets(y,n)
  validate(nEstimators,maxDepth,minSamples,maxFeatures,d,learningRate)
  let r=if rng==nil: newRng(0) else: rng
  result=GradientBoostRegressor(width:d,depth:maxDepth,rate:learningRate)
  let mass=if sampleWeight==nil: newSeq[float64]() else: sampleMass(sampleWeight,n)
  for i in 0..<n:
    if mass.len==0: result.initial+=float64(y.basePtr[i])/float64(n)
    else: result.initial+=float64(y.basePtr[i])*mass[i]
  let pred=emptyOf[float64]([n])
  let residual=empty([n,1])
  for i in 0..<n: pred.basePtr[i]=result.initial
  result.history.add(squaredLoss(y,pred,mass))
  for step in 0..<nEstimators:
    for i in 0..<n:
      residual.basePtr[i]=if mass.len>0 and mass[i]==0: 0'f32
                          else: score(float64(y.basePtr[i])-pred.basePtr[i])
    let t=fitDecisionTree(x,residual,tkRegress,maxDepth,minSamples,maxFeatures,r,sampleWeight)
    let delta=predictTree(t,x)
    for i in 0..<n:
      pred.basePtr[i]+=learningRate*float64(delta.basePtr[i])
      discard score(pred.basePtr[i])
    result.trees.add(t)
    result.history.add(squaredLoss(y,pred,mass))

proc fitGradientBoostRegressor*(raw,y:Tensor;nEstimators=50;maxDepth=3;minSamples=2;
    learningRate=0.1;maxFeatures=0;rng:Rng=nil):GradientBoostRegressor =
  fitGradientBoostRegressor(raw,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,nil)

proc predictGradientBoostRegressor*(m:GradientBoostRegressor;raw:Tensor):Tensor =
  let x=features(raw,false)
  if m==nil or x.shape[1]!=m.width: raise newException(ValueError,"boosting feature mismatch")
  let n=x.shape[0]; let d=m.width; let px=x.basePtr
  result=empty([n,1]); let p=result.basePtr
  parallelForWork(n,float64(n)*float64(max(1,m.trees.len))*float64(max(1,m.depth)),
    proc(first,last:int) {.gcsafe.} =
      for i in first..<last:
        var v=m.initial
        let row=offsetPtr(px,i*d)
        for t in m.trees: v+=m.rate*float64(treePredictOne(t.root,row,d))
        p[i]=score(v))

proc softmax(row,output:ptr UncheckedArray[float64];nc:int):float64 =
  ## Returns log(sum(exp(logits-max))) + max; outputs probabilities.
  var hi=row[0]
  for k in 1..<nc: hi=max(hi,row[k])
  var sum=0.0
  for k in 0..<nc:
    output[k]=exp(row[k]-hi)
    sum+=output[k]
  for k in 0..<nc: output[k]/=sum
  hi+ln(sum)

proc fillProbs(logits,probs:TensorOf[float64];indices:seq[int];nc:int;mass:seq[float64]):float64 =
  for i,k in indices:
    let row=offsetPtr(logits.basePtr,i*nc)
    let lse=softmax(row,offsetPtr(probs.basePtr,i*nc),nc)
    if mass.len==0: result+=(lse-row[k])/float64(indices.len)
    elif mass[i]>0: result+=(lse-row[k])*mass[i]

proc fitGradientBoostClassifier*(raw,y:Tensor;nEstimators=50;maxDepth=3;minSamples=2;
                                learningRate=0.1;maxFeatures=0;rng:Rng=nil;sampleWeight:Tensor):GradientBoostClassifier =
  let x=features(raw,true); let n=x.shape[0]; let d=x.shape[1]
  let lab=classIds(y)
  if lab.len!=n: raise newException(ValueError,"boosting label count mismatch")
  validate(nEstimators,maxDepth,minSamples,maxFeatures,d,learningRate)
  let r=if rng==nil: newRng(0) else: rng
  result=GradientBoostClassifier(width:d,depth:maxDepth,rate:learningRate)
  var mapping=initTable[int,int]()
  let mass=if sampleWeight==nil: newSeq[float64]() else: sampleMass(sampleWeight,n)
  for i,v in lab:
    if mass.len>0 and mass[i]==0: continue
    if v notin mapping:
      mapping[v]=0
      result.ids.add(v)
  result.ids.sort()
  let nc=result.ids.len
  if nc<2: raise newException(ValueError,"boosting needs at least two classes")
  if nEstimators>high(int) div nc: raise newException(ValueError,"too many boosting trees")
  var count=newSeq[int](nc); var weightedCount=newSeq[float64](nc); var indices=newSeq[int](n)
  for k,v in result.ids: mapping[v]=k
  for i,v in lab:
    if mass.len>0 and mass[i]==0: continue
    indices[i]=mapping[v]
    inc count[indices[i]]
    if mass.len>0: weightedCount[indices[i]]+=mass[i]
  for k,c in count:
    result.initial.add(if mass.len==0: ln(float64(c)/float64(n)) else: ln(weightedCount[k]))
  let logits=emptyOf[float64]([n,nc]); let probs=emptyOf[float64]([n,nc])
  for i in 0..<n:
    for k in 0..<nc: logits.basePtr[i*nc+k]=result.initial[k]
  let residual=empty([n,1])
  result.history.add(fillProbs(logits,probs,indices,nc,mass))
  for step in 0..<nEstimators:
    # Each tree in a stage uses the same pre-stage probability tensor.
    for k in 0..<nc:
      for i in 0..<n:
        residual.basePtr[i]=Scalar(float64(ord(indices[i]==k))-probs.basePtr[i*nc+k])
      let t=fitDecisionTree(x,residual,tkRegress,maxDepth,minSamples,maxFeatures,r,sampleWeight)
      let delta=predictTree(t,x)
      for i in 0..<n: logits.basePtr[i*nc+k]+=learningRate*float64(delta.basePtr[i])
      result.trees.add(t)
    result.history.add(fillProbs(logits,probs,indices,nc,mass))

proc fitGradientBoostClassifier*(raw,y:Tensor;nEstimators=50;maxDepth=3;minSamples=2;
    learningRate=0.1;maxFeatures=0;rng:Rng=nil):GradientBoostClassifier =
  fitGradientBoostClassifier(raw,y,nEstimators,maxDepth,minSamples,learningRate,maxFeatures,rng,nil)

type OutputKind = enum outLabels,outLogits,outProbabilities
proc classifierOutput(m:GradientBoostClassifier;raw:Tensor;kind:OutputKind):Tensor =
  let x=features(raw,false)
  if m==nil or x.shape[1]!=m.width: raise newException(ValueError,"boosting feature mismatch")
  let n=x.shape[0]; let d=m.width; let nc=m.ids.len; let px=x.basePtr
  result=empty([n,if kind==outLabels: 1 else: nc]); let p=result.basePtr
  parallelForWork(n,float64(n)*float64(max(nc,m.trees.len))*float64(max(1,m.depth)),
    proc(first,last:int) {.gcsafe.} =
      let scratch=emptyOf[float64]([nc]); let z=scratch.basePtr
      let probs=emptyOf[float64]([nc])
      for i in first..<last:
        let row=offsetPtr(px,i*d)
        for k in 0..<nc: z[k]=m.initial[k]
        for j,t in m.trees: z[j mod nc]+=m.rate*float64(treePredictOne(t.root,row,d))
        case kind
        of outLabels:
          var best=0
          for k in 1..<nc:
            if z[k]>z[best]: best=k
          p[i]=Scalar(m.ids[best])
        of outLogits:
          for k in 0..<nc: p[i*nc+k]=score(z[k])
        of outProbabilities:
          discard softmax(z,probs.basePtr,nc)
          for k in 0..<nc: p[i*nc+k]=Scalar(probs.basePtr[k]))

proc predictGradientBoostClassifier*(m:GradientBoostClassifier;x:Tensor):Tensor =
  classifierOutput(m,x,outLabels)
proc decisionGradientBoostClassifier*(m:GradientBoostClassifier;x:Tensor):Tensor =
  classifierOutput(m,x,outLogits)
proc predictGradientBoostProba*(m:GradientBoostClassifier;x:Tensor):Tensor =
  classifierOutput(m,x,outProbabilities)

proc checkHistory(history:seq[float64];stages:int) =
  codecCheck(history.len>0 and history.len-1==stages,"invalid boosting loss history")
  for v in history: codecCheck(finiteNumber(v) and v>=0,"invalid boosting loss")
proc checkTrees(trees:seq[DecisionTree];width,depth:int) =
  for t in trees:
    codecCheck(classicWidth(t)==width and t.maxDepth==depth and t.kind==tkRegress,
      "invalid residual tree")
proc classicWidth*(m:GradientBoostRegressor):int =
  codecCheck(m!=nil and m.width>0 and m.depth in 0..MaxTreeDepth and
    finiteNumber(m.initial) and finiteNumber(m.rate) and m.rate>0 and m.rate<=1,
    "invalid boosted regressor")
  checkHistory(m.history,m.trees.len)
  checkTrees(m.trees,m.width,m.depth)
  m.width
proc classicWidth*(m:GradientBoostClassifier):int =
  codecCheck(m!=nil and m.width>0 and m.depth in 0..MaxTreeDepth and
    finiteNumber(m.rate) and m.rate>0 and m.rate<=1,"invalid boosted classifier")
  checkIds(m.ids,2)
  codecCheck(m.initial.len==m.ids.len and m.trees.len mod m.ids.len==0,"invalid multiclass boosting stages")
  checkHistory(m.history,m.trees.len div m.ids.len)
  checkTrees(m.trees,m.width,m.depth)
  m.width
proc putTrees(w:var ClassicWriter;trees:seq[DecisionTree]) =
  w.putCount(trees.len)
  for t in trees: w.encodeClassicPayload(t)
proc getTrees(r:var ClassicReader):seq[DecisionTree] =
  let n=r.getCount(38)
  for i in 0..<n: result.add(r.decodeClassicPayload(DecisionTree))
proc encodeClassicPayload*(w:var ClassicWriter;m:GradientBoostRegressor) =
  w.putInt(classicWidth(m)); w.putInt(m.depth); w.putF64(m.rate); w.putF64(m.initial)
  w.putSeq64(m.history); w.putTrees(m.trees)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[GradientBoostRegressor]):GradientBoostRegressor =
  result=GradientBoostRegressor(width:r.getInt(),depth:r.getInt(),rate:r.getF64(),initial:r.getF64())
  result.history=r.getSeq64(); result.trees=r.getTrees()
  discard classicWidth(result)
proc encodeClassicPayload*(w:var ClassicWriter;m:GradientBoostClassifier) =
  w.putInt(classicWidth(m)); w.putInt(m.depth); w.putF64(m.rate); w.putIds(m.ids,2)
  w.putSeq64(m.initial); w.putSeq64(m.history); w.putTrees(m.trees)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[GradientBoostClassifier]):GradientBoostClassifier =
  result=GradientBoostClassifier(width:r.getInt(),depth:r.getInt(),rate:r.getF64(),ids:r.getIds(2))
  result.initial=r.getSeq64(); result.history=r.getSeq64(); result.trees=r.getTrees()
  discard classicWidth(result)
