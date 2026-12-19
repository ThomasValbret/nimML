## Numerical oracles, sparse parity, nonlinear learning, parallel inference.
import std/math
import nimml

proc data(shape:openArray[int];v:openArray[float32]):Tensor =
  result=empty(shape)
  doAssert result.numel==v.len
  for i,x in v: result.basePtr[i]=x
proc near(a,b:float64;tol=1e-6) =
  doAssert abs(a-b)<=tol, $a & " != " & $b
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

# Analytic minimizer: w^2/2 + 2(1-w)^2 -> w=0.8.
let x=data([2,1],[-1'f32,1]); let y=data([2],[-3'f32,7])
let m=fitLinearSVM(x,y,biasScale=0,tol=1e-10)
doAssert classes(m)== @[-3,7]
doAssert svmDiagnostics(m)[0].converged
let margins=decisionLinearSVM(m,x)
near(margins.basePtr[0],0.8)
near(margins.basePtr[1],-0.8)
near(margins.basePtr[2],-0.8)
near(margins.basePtr[3],0.8)
close(predictLinearSVM(m,x),y.reshape([2,1]))
let sparse=fitLinearSVM(toCSR(x),y,biasScale=0,tol=1e-10)
close(decisionLinearSVM(sparse,toCSR(x)),margins,0)
close(decisionLinearSVM(sparse,x),margins,0)
doAssert not svmDiagnostics(fitLinearSVM(x,y,biasScale=0,maxEpochs=1,tol=1e-10))[0].converged
rejects: discard fitLinearSVM(x,y,cost=0)
rejects: discard fitLinearSVM(x,y,biasScale=Inf)
rejects: discard fitLinearSVM(x,zeros([2]))
rejects: discard fitLinearSVM(x,data([2],[0'f32,1.2]))
rejects: discard predictLinearSVM(m,zeros([1,2]))
rejects: discard fitLinearSVM(data([2,1],[0'f32,NaN.float32]),y)
let shifted=data([4,1],[4'f32,5,8,9])
let binary=data([4],[-3'f32,-3,7,7])
let intercept=fitLinearSVM(shifted,binary,cost=100,tol=1e-3,maxEpochs=20000,biasScale=5)
close(predictLinearSVM(intercept,shifted),binary.reshape([4,1]))

# Exact RBF dual oracle for two symmetric labels, b=0:
# alpha=1/(1-exp(-4 gamma)+0.5/C), margin=(1-exp(-4 gamma))*alpha.
let k=fitKernelSVM(x,y,gamma=0.5,biasScale=0,tol=1e-10)
let expected=(1-exp(-2.0))/(1-exp(-2.0)+0.5)
near(decisionKernelSVM(k,x).basePtr[0],expected)
doAssert supportCount(k)==2 and svmDiagnostics(k)[0].converged
let xorX=data([4,2],[-1'f32,-1,-1,1,1,-1,1,1])
let xorY=data([4],[-3'f32,7,7,-3])
let xorM=fitKernelSVM(xorX,xorY,gamma=1.0,cost=10,tol=1e-8)
close(predictKernelSVM(xorM,xorX),xorY.reshape([4,1]))
rejects: discard fitKernelSVM(xorX,xorY,maxKernelBytes=127)
discard fitKernelSVM(xorX,xorY,maxKernelBytes=128)
rejects: discard fitKernelSVM(xorX,xorY,gamma= -1)

let groups=data([6,3],[3'f32,0,0,4,0,0,0,3,0,0,4,0,0,0,3,0,0,4])
let ids=data([6],[42'f32,42,-5,-5,9,9])
let multi=fitLinearSVM(groups,ids,rng=newRng(42),tol=1e-6)
doAssert classes(multi)== @[-5,9,42]
close(predictLinearSVM(multi,groups),ids.reshape([6,1]))
let multiSparse=fitLinearSVM(toCSR(groups),ids,rng=newRng(42),tol=1e-6)
close(decisionLinearSVM(multi,groups),decisionLinearSVM(multiSparse,groups),0)
let multiKernel=fitKernelSVM(groups,ids,gamma=0.5)
close(predictKernelSVM(multiKernel,groups),ids.reshape([6,1]))

# Regression baseline/stage oracle.
let rx=data([4,1],[-2'f32,-1,1,2]); let ry=data([4],[1'f32,1,5,5])
let baseline=fitGradientBoostRegressor(rx,ry,nEstimators=0)
close(predictGradientBoostRegressor(baseline,rx),full([4,1],3))
near(lossHistory(baseline)[0],4)
let reg=fitGradientBoostRegressor(rx,ry,nEstimators=1,maxDepth=1,learningRate=1.0)
close(predictGradientBoostRegressor(reg,rx),ry.reshape([4,1]))
near(lossHistory(reg)[1],0)
let slow=fitGradientBoostRegressor(rx,ry,nEstimators=20,maxDepth=1,learningRate=0.2)
let hist=lossHistory(slow)
doAssert hist.len==21
for i in 1..<hist.len: doAssert hist[i]<=hist[i-1]+1e-12
doAssert hist[^1]<0.001
near(predictGradientBoostRegressor(reg,data([2,1],[-1.5'f32,1.5])).basePtr[1],5)
rejects: discard fitGradientBoostRegressor(rx,ry,learningRate=1.01)
rejects: discard fitGradientBoostRegressor(rx,ry,nEstimators= -1)
rejects: discard fitGradientBoostRegressor(rx,zeros([4,2]))

# One stage of softmax boosting: balanced classes -> initial -ln(3),
# each perfectly isolating tree predicts residual 2/3 or -1/3.
let cls=fitGradientBoostClassifier(groups,ids,nEstimators=1,maxDepth=2,learningRate=1.0)
let z=decisionGradientBoostClassifier(cls,groups)
let probs=predictGradientBoostProba(cls,groups)
doAssert classes(cls)== @[-5,9,42]
for i in 0..<6:
  let correct=(if i<2: 2 elif i<4: 0 else: 1)
  var sum=0.0
  for j in 0..<3:
    near(z.basePtr[3*i+j],-ln(3.0)+(if j==correct: 2.0/3 else: -1.0/3))
    near(probs.basePtr[3*i+j],(if j==correct: exp(1.0) else: 1.0)/(exp(1.0)+2))
    sum+=probs.basePtr[3*i+j]
  near(sum,1)
close(predictGradientBoostClassifier(cls,groups),ids.reshape([6,1]))
let bcls=fitGradientBoostClassifier(rx,binary,nEstimators=20,maxDepth=1)
doAssert lossHistory(bcls)[^1]<lossHistory(bcls)[0]
close(predictGradientBoostClassifier(bcls,rx),binary.reshape([4,1]))
rejects: discard fitGradientBoostClassifier(rx,zeros([4]))

# Held-out calibration analytic optimum: 3 correct, 1 incorrect, logit
# gap 4; probability 3/4 implies T=4/log(3).
let logits=data([4,2],[4'f32,0,4,0,4,0,4,0])
let held=data([4],[0'f32,0,0,1])
let cal=fitTemperatureScaling(logits,held)
near(cal.temperature,4/ln(3.0),1e-8)
doAssert cal.afterNll<cal.beforeNll
let calibrated=applyTemperatureScaling(cal,logits)
near(calibrated.basePtr[0],0.75)
near(calibrated.basePtr[1],0.25)
near(fitTemperatureScaling(zeros([4,2]),held).temperature,1)
rejects: discard fitTemperatureScaling(logits,full([4],2))
rejects: discard fitTemperatureScaling(logits,held,minTemperature=2)
rejects: discard applyTemperatureScaling(cal,zeros([2,3]))
let extreme=data([2,2],[3e38'f32,-3e38,-3e38,3e38])
let extremeCal=fitTemperatureScaling(extreme,data([2],[0'f32,1]))
close(applyTemperatureScaling(extremeCal,extreme),data([2,2],[1'f32,0,0,1]))

# Pipeline wrappers: external labels; regression shapes.
close(fitPipeline(pipeline([standardizeStep()],linearSVMEstimator()),x,y).predict(x),y.reshape([2,1]))
close(fitPipeline(pipeline([],kernelSVMEstimator(cost=10,gamma=1)),xorX,xorY).predict(xorX),xorY.reshape([4,1]))
close(fitPipeline(pipeline([],gradientBoostRegressorEstimator(nEstimators=1,learningRate=1)),rx,ry).predict(rx),ry.reshape([4,1]))
close(fitPipeline(pipeline([],gradientBoostClassifierEstimator(nEstimators=2)),groups,ids).predict(groups),ids.reshape([6,1]))

# Exercise actual row-parallel inference and deterministic tree training.
let query=empty([24000,3])
for i in 0..<24000:
  for j in 0..<3: query.basePtr[i*3+j]=groups.basePtr[(i mod 6)*3+j]
let mono=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
let parallel=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
let q1=withContext(mono): decisionLinearSVM(multi,query)
let q4=withContext(parallel): decisionLinearSVM(multi,query)
close(q1,q4,0)
let k1=withContext(mono): decisionKernelSVM(multiKernel,query)
let k4=withContext(parallel): decisionKernelSVM(multiKernel,query)
close(k1,k4,0)
let p1=withContext(mono): predictGradientBoostProba(cls,query)
let p4=withContext(parallel): predictGradientBoostProba(cls,query)
close(p1,p4,0)
echo "supervised ensembles: all analytical and parity oracles passed"
# Strided input and tracked Gram allocation.
close(decisionLinearSVM(multi,groups.transpose.contiguous.transpose),decisionLinearSVM(multi,groups),0)
let smallBudget=newExecutionContext(threads=1,memoryLimit=64)
withContext(smallBudget):
  var limited=false
  try: discard fitKernelSVM(xorX,xorY)
  except MemoryLimitError: limited=true
  doAssert limited and smallBudget.memoryUsed==0
shutdown(smallBudget)
shutdown(mono); shutdown(parallel)
