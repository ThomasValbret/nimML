## Direct weighted NB and squared-hinge SVM contracts; never silence failures.
import std/math
import nimml

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-6) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and abs(a-b)<=tol, $a & " != " & $b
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

let x=data([6,1],[0'f32,2,4,10,14,1000])
let y=data([6],[-4'f32,-4,-4,7,7,99])
let w=data([6],[1'f32,2,1,1,3,0])
let g=fitGaussianNB(x,y,w,smoothing=0.25'f32)
doAssert g.classes== @[-4,7]
close(g.mean,data([2,1],[2'f32,13]))
close(g.varr,data([2,1],[2.25'f32,3.25]))
for v in g.logPrior: near(v,ln(0.5))
let query=data([4,1],[2'f32,5,13,1e30])
let gp=g.predictGaussianProba(query)
for i in 0..<4: near(float64(gp.basePtr[2*i])+float64(gp.basePtr[2*i+1]),1)
doAssert g.predictGaussianNB(query).basePtr[3]==7 # F32 squared difference would overflow
let gw=fitGaussianNB(x,y,data([6],[4'f32,8,4,4,12,0]),smoothing=0.25'f32)
doAssert encodeClassicModel(gw)==encodeClassicModel(g)
close(decodeClassicModel(encodeClassicModel(g),GaussianNB).predictGaussianProba(query),gp,0)
# Existing unweighted fit still uses sample variance.
let legacy=fitGaussianNB(data([2,1],[0'f32,2]),data([2],[7'f32,7]),smoothing=0.25'f32)
near(legacy.varr.basePtr[0],2.25)
near(fitGaussianNB(data([2,1],[0'f32,2]),data([2],[7'f32,7]),ones([2]),smoothing=0.25'f32).varr.basePtr[0],1.25)
let extremeG=fitGaussianNB(data([3,1],[1e20'f32,0,3]),data([3],[-4'f32,-4,7]),
  data([3],[1e30'f32,1e-30,1e-30]),smoothing=1e-30'f32)
doAssert extremeG.varr.basePtr[0]>1e-21'f32 and extremeG.varr.basePtr[0]<1e-19'f32
doAssert extremeG.logPrior[1]< -100
let one=fitGaussianNB(x,y,data([6],[1'f32,0,0,0,0,0]))
doAssert one.classes== @[-4]
close(one.predictGaussianProba(query),ones([4,1]),0)
# Non-contiguous dense views + constant/large shifted features.
let sx=data([2,4],[1e8'f32,1e8'f32+8,1e8'f32+16,1e8'f32+24,0,2,3,7]).transpose()
let sy=data([4],[-4'f32,-4,7,7]); let sw=data([4],[1'f32,3,1,3])
let shifted=fitGaussianNB(sx,sy,sw,smoothing=0.25'f32)
near(shifted.varr.basePtr[0],12.25)
close(shifted.predictGaussianProba(sx),fitGaussianNB(sx.contiguous,sy,sw,smoothing=0.25'f32).predictGaussianProba(sx),0)
rejects: discard fitGaussianNB(data([2,1],[-1e30'f32,1e30]),data([2],[7'f32,7]),ones([2]))
# Zero-mass rows still validated.
let counts=data([6,2],[2'f32,0,1,1,0,2,0,3,1,4,1000,1000])
let mq=data([3,2],[0'f32,0,1,0,0,1])
let mn=fitMultinomialNB(counts,y,w,alpha=1.0)
let ms=fitMultinomialNB(toCSR(counts),y,w,alpha=1.0)
doAssert mn.classes== @[-4,7]
doAssert encodeClassicModel(mn)==encodeClassicModel(ms)
let mp=mn.predictMultinomialProba(mq)
near(mp.basePtr[0],0.5); near(mp.basePtr[1],0.5)
near(mp.basePtr[2],5.0/7); near(mp.basePtr[4],5.0/13)
close(ms.predictMultinomialProba(toCSR(mq)),mp,0)
close(decodeClassicModel(encodeClassicModel(mn),MultinomialNB).predictMultinomialProba(mq),mp,0)
let repeated=gatherCsrRows(toCSR(counts),[0,1,1,2,3,4,4,4])
let ry=data([8],[-4'f32,-4,-4,-4,7,7,7,7])
close(fitMultinomialNB(repeated,ry,alpha=1).predictMultinomialProba(mq),mp,0)
let huge=fitMultinomialNB(toCSR(counts),y,w,alpha=1e308)
close(huge.predictMultinomialProba(mq),full([3,2],0.5),1e-6)
rejects: discard fitMultinomialNB(data([6,1],[1'f32,1,1,1,1,-1]),y,w)
rejects: discard fitMultinomialNB(counts,y,w,alpha=0)

# Analytic weighted linear optimum: beta=2*C*sum(weights)/(1+2*C*sum(weights)).
let ax=data([3,1],[-1'f32,1,1e10])
let ay=data([3],[-4'f32,7,99])
let aw=data([3],[1'f32,3,0])
let aq=data([2,1],[-1'f32,1])
let linear=fitLinearSVM(ax,ay,aw,cost=1.0,biasScale=0,tol=1e-11,maxEpochs=10000)
doAssert linear.classes== @[-4,7]
for d in linear.svmDiagnostics: doAssert d.converged
let margin=linear.decisionLinearSVM(aq)
near(margin.basePtr[0],8.0/9); near(margin.basePtr[1], -8.0/9)
near(margin.basePtr[3],8.0/9)
let sparse=fitLinearSVM(toCSR(ax),ay,aw,cost=1.0,biasScale=0,tol=1e-11,maxEpochs=10000)
doAssert encodeClassicModel(linear)==encodeClassicModel(sparse)
close(sparse.decisionLinearSVM(toCSR(aq)),margin,0)
close(decodeClassicModel(encodeClassicModel(linear),LinearSVM).decisionLinearSVM(aq),margin,0)
# Raw weights: multiplying weights by 2 is the same as doubling cost.
let scaled=fitLinearSVM(ax,ay,data([3],[2'f32,6,0]),biasScale=0,tol=1e-10,maxEpochs=10000)
let higherCost=fitLinearSVM(ax,ay,aw,cost=2,biasScale=0,tol=1e-10,maxEpochs=10000)
close(scaled.decisionLinearSVM(aq),higherCost.decisionLinearSVM(aq),0)
# Unit weights are exactly the old SVM path, including seeded diagnostics.
let twoY=data([2],[-4'f32,7])
let old=fitLinearSVM(aq,twoY,rng=newRng(7))
let unit=fitLinearSVM(aq,twoY,ones([2]),rng=newRng(7))
doAssert encodeClassicModel(old)==encodeClassicModel(unit)
let oldK=fitKernelSVM(aq,twoY,rng=newRng(7))
let unitK=fitKernelSVM(aq,twoY,ones([2]),rng=newRng(7))
doAssert encodeClassicModel(oldK)==encodeClassicModel(unitK)
# Positive-mass Gram only: two rows * two rows * 8 bytes.
let kern=fitKernelSVM(ax,ay,aw,gamma=0.5,biasScale=0,tol=1e-11,maxEpochs=10000,maxKernelBytes=32)
doAssert kern.classes== @[-4,7] and kern.supportCount==2
for d in kern.svmDiagnostics: doAssert d.converged
let km=kern.decisionKernelSVM(aq)
close(decodeClassicModel(encodeClassicModel(kern),KernelSVM).decisionKernelSVM(aq),km,0)
rejects: discard fitKernelSVM(ax,ay,aw,maxKernelBytes=31)
let repX=data([4,1],[-1'f32,1,1,1])
let repY=data([4],[-4'f32,7,7,7])
let rep=fitKernelSVM(repX,repY,gamma=0.5,biasScale=0,tol=1e-11,maxEpochs=10000)
close(rep.decisionKernelSVM(aq),km,1e-6)

for invalid in [zeros([6]),data([6],[1'f32,1,1,1,1,-1]),data([6],[1'f32,1,1,1,1,NaN.float32]),ones([6,2]),ones([5])]:
  rejects: discard fitGaussianNB(x,y,invalid)
  rejects: discard fitMultinomialNB(counts,y,invalid)
  rejects: discard fitLinearSVM(x,y,invalid)
  rejects: discard fitLinearSVM(toCSR(x),y,invalid)
  rejects: discard fitKernelSVM(x,y,invalid)
rejects: discard fitLinearSVM(ax,ay,data([3],[1'f32,0,0]))
rejects: discard fitKernelSVM(ax,ay,data([3],[1'f32,0,0]))
let bady=data([6],[-4'f32,-4,-4,7,7,0.5])
rejects: discard fitGaussianNB(x,bady,w)
rejects: discard fitMultinomialNB(counts,bady,w)
rejects: discard fitLinearSVM(x,bady,w)
rejects: discard fitKernelSVM(x,bady,w)
let badx=data([6,1],[0'f32,2,4,10,14,Inf.float32])
rejects: discard fitGaussianNB(badx,y,w)
rejects: discard fitLinearSVM(badx,y,w)
rejects: discard fitKernelSVM(badx,y,w)
rejects: discard fitLinearSVM(ax,ay,aw,cost=1e-310)
rejects: discard fitKernelSVM(ax,ay,aw,cost=1e-310)
let small=fitLinearSVM(ax,ay,aw,maxEpochs=1,tol=1e-12,biasScale=0)
doAssert not small.svmDiagnostics[0].converged
rejects: discard fitWeightedPipeline(weightedPipeline([],weightedLinearSVMEstimator(maxEpochs=1,tol=1e-12,biasScale=0)),ax,ay,aw)

# Pipeline modes, sorted probability columns and frozen codecs.
let gspec=persistentWeightedPipeline([],persistentWeightedGaussianNBEstimator(smoothing=0.25'f32,probabilities=true,classOrder= @[-4,7]))
let fitted=fitWeightedPipeline(gspec,x,y,w)
close(fitted.predict(query),gp,0)
close(decodeClassicModel(encodeClassicModel(fitted),FittedPipeline).predict(query),gp,0)
let mspec=persistentWeightedPipeline([],persistentWeightedMultinomialNBEstimator(probabilities=true,classOrder= @[-4,7]))
close(fitWeightedPipeline(mspec,counts,y,w).predict(mq),mp,0)
close(decodeClassicModel(encodeClassicModel(fitWeightedPipeline(mspec,counts,y,w)),FittedPipeline).predict(mq),mp,0)
rejects: discard weightedGaussianNBEstimator(probabilities=true)
rejects: discard fitWeightedPipeline(persistentWeightedPipeline([],persistentWeightedGaussianNBEstimator(probabilities=true,classOrder= @[-4,7,99])),x,y,w)
let denseLinear=persistentWeightedPipeline([],persistentWeightedLinearSVMEstimator(biasScale=0,tol=1e-9,maxEpochs=10000))
let denseKernel=persistentWeightedPipeline([],persistentWeightedKernelSVMEstimator(gamma=0.5,biasScale=0,tol=1e-9,maxEpochs=10000))
for spec in [denseLinear,denseKernel]:
  let model=fitWeightedPipeline(spec,ax,ay,aw)
  close(model.predict(aq),decodeClassicModel(encodeClassicModel(model),FittedPipeline).predict(aq),0)
let ssvc=sparsePipeline([],sparseLinearSVMEstimator(biasScale=0,tol=1e-9,maxEpochs=10000))
let sp=fitSparsePipeline(ssvc,toCSR(ax),ay,aw)
close(sp.predict(toCSR(aq)),linear.predictLinearSVM(aq),0)
close(decodeClassicModel(encodeClassicModel(sp),FittedSparsePipeline).predict(toCSR(aq)),sp.predict(toCSR(aq)),0)
let snb=sparsePipeline([],sparseMultinomialNBEstimator(probabilities=true,classOrder= @[-4,7]))
let spnb=fitSparsePipeline(snb,toCSR(counts),y,w)
close(spnb.predict(toCSR(mq)),mp,0)
close(decodeClassicModel(encodeClassicModel(spnb),FittedSparsePipeline).predict(toCSR(mq)),mp,0)
let incremental=fitSparsePipeline(sparsePipeline([],sparseIncrementalMultinomialNBEstimator(probabilities=true,classOrder= @[-4,7])),toCSR(counts),y,w)
close(incremental.predict(toCSR(mq)),mp)
let folds=[FoldIndices(train: @[0,1,3,4],test: @[2,5]),FoldIndices(train: @[1,2,3,4],test: @[0])]
let cv=evaluateSparsePipelineSplits(snb,toCSR(counts),y,folds,
  proc(p,y,w:Tensor):float64 = float64(p.basePtr[0]),w)
doAssert cv.foldWeights== @[1.0,1.0]
let oof=sparseOutOfFoldPredict(snb,toCSR(counts),y,folds,w)
doAssert oof.rows== @[0,2,5] and oof.predictions.shape== @[3,2]

# Multicore Gaussian weighted statistics and probabilities: byte-exact.
let bx=empty([256,72]); let by=empty([256]); let bw=empty([256])
for i in 0..<256:
  by.basePtr[i]=Scalar(i mod 3); bw.basePtr[i]=Scalar(i mod 5)
  for j in 0..<72: bx.basePtr[i*72+j]=Scalar((i*3+j*13+i*j mod 19) mod 73)
var gb:string; var pp:Tensor
for budget in [1,4]:
  let ctx=newExecutionContext(threads=budget,backend=backendScalar,deterministic=true)
  withContext(ctx):
    let model=fitGaussianNB(bx,by,bw)
    let prob=model.predictGaussianProba(bx)
    let bytes=encodeClassicModel(model)
    if budget==1: gb=bytes; pp=prob
    else: doAssert bytes==gb; close(prob,pp,0)
  shutdown(ctx)
echo "weighted NB/SVM passed"
