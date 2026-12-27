import std/[json, math, os]
import nimml/core/[tensor, dtype, autograd, alloc]
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/backend/precision/ordered_contract
import nimml/ops/[typed_normalization, typed_logits]
import nimml/nn/typed_mlp
import nimml/optim/typed_optimizer

let fixture=parseFile("tests/fixtures/typed_norm_logits.json")
var checked32,checked64:int
var max32,max64:float64
var observations=newJArray()

template reject(body: untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

proc load[F:SomeFloat](j:JsonNode; shape:openArray[int]; _:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](shape)
  doAssert j.len==result.numel
  for i in 0..<j.len: result.basePtr[i]=F(j[i].getFloat())

proc ajson[F:SomeFloat](t:TensorOf[F]; divisor=1.0):JsonNode =
  result=newJArray()
  var cur=newTensorReadCursor(t)
  for i in 0..<t.numel: result.add(%(float64(nextTensorValue(cur))/divisor))

proc checkArray[F:SomeFloat](actual,expected:JsonNode; label:string; _:typedesc[F]) =
  doAssert actual.len==expected.len,label & " length"
  for i in 0..<actual.len:
    let a=actual[i].getFloat(); let e=expected[i].getFloat(); let d=abs(a-e)
    doAssert classify(a) notin {fcNan,fcInf,fcNegInf},label
    when F is float64:
      inc checked64; max64=max(max64,d)
      doAssert d<=1e-11*max(1.0,abs(e)),label & " [" & $i & "] " & $a & " != " & $e
    else:
      inc checked32; max32=max(max32,d)
      doAssert d<=4e-5*max(1.0,abs(e)),label & " [" & $i & "] " & $a & " != " & $e

proc relevant[F](c:JsonNode; _:typedesc[F]):bool =
  let dt=c["dtype"].getStr()
  dt=="both" or (dt=="f32" and F is float32) or (dt=="f64" and F is float64)

proc checkGrad[F:SomeFloat](g:TypedNormGradients[F]; c:JsonNode; _:typedesc[F]) =
  let r=c["oracle"]; let name=c["name"].getStr()
  checkArray(ajson(g.dx),r["dx"],name & " dx",F)
  checkArray(ajson(g.dGamma),r["dGamma"],name & " gamma",F)
  checkArray(ajson(g.dBeta),r["dBeta"],name & " beta",F)

proc strided[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  # Noncontiguous transpose of a separately allocated backing matrix.
  let n=x.shape[0]; let c=x.shape[1]; let t=emptyOf[F]([c,n])
  for i in 0..<n:
    for j in 0..<c: t.basePtr[j*n+i]=x.basePtr[i*c+j]
  unsafeTranspose(t)

proc normCases[F:SomeFloat](_:typedesc[F]) =
  for c in fixture["norms"]:
    if not relevant(c,F): continue
    let n=c["n"].getInt(); let d=c["c"].getInt()
    let x=load(c["x"],[n,d],F); let g=load(c["gamma"],[d],F)
    let b=load(c["beta"],[d],F); let dy=load(c["dy"],[n,d],F)
    let eps=F(c["epsilon"].getFloat())
    for view in [x,strided(x)]:
      let r=typedLayerNormForward(view,g,b,eps)
      checkArray(ajson(r.output),c["oracle"]["output"],c["name"].getStr() & " output",F)
      checkGrad(typedNormBackward(r.cache,strided(dy)),c,F)
      checkGrad(typedNormBackwardAccurate(r.cache,strided(dy)),c,F)
      checkGrad(typedNormBackwardAccurate(r.cache,strided(dy),residualProjection=true),c,F)
      let precise=typedLayerNormForward(view,g,b,eps,accurateForward=true)
      checkArray(ajson(precise.output),c["oracle"]["output"],c["name"].getStr() & " precise output",F)
      checkGrad(typedNormBackwardAccurate(precise.cache,strided(dy),residualProjection=true),c,F)
      let preciseNoCapture=typedLayerNormForward(view,g,b,eps,false,true)
      doAssert preciseNoCapture.cache==nil and ajson(preciseNoCapture.output)==ajson(precise.output)
      let y=typedLayerNormForward(view,g,b,eps,false)
      doAssert y.cache==nil and ajson(y.output)==ajson(r.output)
    let xt=x.to(F); let gt=g.to(F); let bt=b.to(F)
    xt.requiresGrad=true; gt.requiresGrad=true; bt.requiresGrad=true
    let outp=typedLayerNorm(xt,gt,bt,eps)
    # Forward cache must not depend on later writes to public inputs/parameters.
    xt.basePtr[0]=F(-17); gt.basePtr[0]=F(9); outp.basePtr[0]=F(13)
    backward(outp,dy)
    checkGrad(TypedNormGradients[F](dx:xt.grad,dGamma:gt.grad,dBeta:bt.grad),c,F)
    reject: discard typedLayerNormForward(xt,gt,bt,eps)
  let eps=F(fixture["epsilon"].getFloat()); let mom=F(fixture["momentum"].getFloat())
  let state=newTypedBatchNorm1d(4,F,eps,mom)
  let trackedState=newTypedBatchNorm1d(4,F,eps,mom)
  var first:TypedNormCache[F]
  var firstDy:TensorOf[F]
  for i in 0..<fixture["batchNorm"].len:
    let c=fixture["batchNorm"][i]
    let n=c["n"].getInt(); let width=c["c"].getInt()
    let x=load(c["x"],[n,width],F); let g=load(c["gamma"],[width],F)
    let b=load(c["beta"],[width],F); let dy=load(c["dy"],[n,width],F)
    let training=c["training"].getBool()
    let r=typedBatchNormForward(state,strided(x),g,b,training)
    checkArray(ajson(r.output),c["oracle"]["output"],"BN output",F)
    checkGrad(typedNormBackward(r.cache,strided(dy)),c,F)
    checkGrad(typedNormBackwardAccurate(r.cache,strided(dy)),c,F)
    checkGrad(typedNormBackwardAccurate(r.cache,strided(dy),residualProjection=true),c,F)
    if i==0: first=r.cache; firstDy=dy
    let stats=state.runningStats
    checkArray(ajson(stats.mean),c["runningMean"],"BN mean",F)
    checkArray(ajson(stats.variance),c["runningVar"],"BN var",F)
    doAssert stats.updates==uint64(min(i+1,2))
    x.requiresGrad=true; g.requiresGrad=true; b.requiresGrad=true
    let y=typedBatchNorm(trackedState,x,g,b,training)
    backward(y,dy)
    checkGrad(TypedNormGradients[F](dx:x.grad,dGamma:g.grad,dBeta:b.grad),c,F)
    let tstats=trackedState.runningStats
    doAssert ajson(stats.mean)==ajson(tstats.mean) and ajson(stats.variance)==ajson(tstats.variance)
  # Reuse the original context after later training/eval calls.
  checkGrad(typedNormBackward(first,firstDy),fixture["batchNorm"][0],F)
  let old=state.runningStats
  old.mean.basePtr[0]=F(123)
  let before=state.runningStats
  doAssert old.mean.basePtr[0]!=before.mean.basePtr[0] # external snapshot is independent
  let x=onesOf[F]([2,4]); let g=onesOf[F]([4]); let b=zerosOf[F]([4])
  x.basePtr[7]=F(NaN) # failure in last feature, after other channels staged
  reject: discard typedBatchNormForward(state,x,g,b)
  let after=state.runningStats
  doAssert after.updates==before.updates and ajson(after.mean)==ajson(before.mean) and ajson(after.variance)==ajson(before.variance)
  reject: discard typedBatchNormForward(state,onesOf[F]([1,4]),g,b)
  reject: discard typedLayerNormForward(onesOf[F]([2,4]),g,b,F(0))
  reject: discard typedLayerNormForward(onesOf[F]([0,4]),g,b,eps)
  reject: discard typedNormBackward(first,onesOf[F]([1,4]))
  reject: discard typedNormBackward(TypedNormCache[F](),onesOf[F]([1,4]))

  # Variance would overflow; normalized values are nevertheless representable.
  let extreme=(when F is float64: F(1e300) else: F(1e30))
  let xx=emptyOf[F]([1,2]); xx.basePtr[0]=extreme; xx.basePtr[1]= -extreme
  let e=typedLayerNormForward(xx,onesOf[F]([2]),zerosOf[F]([2]),eps)
  doAssert abs(e.output.basePtr[0]-F(1))<=F(1e-6) and abs(e.output.basePtr[1]+F(1))<=F(1e-6)
  let huge=(when F is float64: F(1.6e308) else: F(3e38))
  xx.basePtr[0]=huge; xx.basePtr[1]= -huge
  let e2=typedLayerNormForward(xx,onesOf[F]([2]),zerosOf[F]([2]),eps)
  doAssert abs(e2.output.basePtr[0]-F(1))<=F(1e-6) and abs(e2.output.basePtr[1]+F(1))<=F(1e-6)
  let overflowState=newTypedBatchNorm1d(1,F,eps,mom)
  let ex=unsafeTranspose(xx)
  reject: discard typedBatchNormForward(overflowState,ex,onesOf[F]([1]),zerosOf[F]([1]))
  doAssert overflowState.runningStats.updates==0
  # Even subnormal equal adjoints belong to the shift null direction.
  let sub=(when F is float64: cast[float64](1'u64) else: cast[float32](1'u32))
  let constant=typedLayerNormForward(onesOf[F]([1,2]),onesOf[F]([2]),zerosOf[F]([2]),eps)
  let dsub=typedNormBackward(constant.cache,fullOf[F]([1,2],sub))
  doAssert dsub.dx.basePtr[0]==F(0) and dsub.dx.basePtr[1]==F(0)
  let rsub=typedNormBackwardAccurate(constant.cache,fullOf[F]([1,2],sub),residualProjection=true)
  doAssert rsub.dx.basePtr[0]==F(0) and rsub.dx.basePtr[1]==F(0)


proc logitCases[F:SomeFloat](_:typedesc[F]) =
  for c in fixture["logits"]:
    if not relevant(c,F): continue
    let n=c["n"].getInt(); let d=c["c"].getInt()
    let x=load(c["x"],[n,d],F); let dy=load(c["dy"],[n,d],F)
    var labs:seq[int]
    for j in c["labels"]: labs.add(j.getInt())
    let oracle=c["oracle"]; let name=c["name"].getStr()
    for v in [x,strided(x)]:
      let r=crossEntropyLogitsRaw(v,labs)
      doAssert r.samples==n
      resetTensorAllocationCount()
      let wide=crossEntropyLogitsRaw(v,labs,accurateLoss=true)
      doAssert tensorAllocationCount()==1
      doAssert equalMem(wide.gradient.basePtr,r.gradient.basePtr,r.gradient.numel*sizeof(F))
      checkArray(%*[float64(wide.sumLoss)],oracle["loss"],name & " wide loss",F)
      when F is float64:doAssert wide.sumLoss==r.sumLoss
      else:
        let ref64=crossEntropyLogitsRaw(v.to(float64),labs)
        doAssert wide.sumLoss==F(ref64.sumLoss)
      checkArray(%*[float64(r.sumLoss)],oracle["loss"],name & " loss",F)
      checkArray(ajson(r.gradient),oracle["dx"],name & " dx",F)
      checkArray(ajson(softmaxLogitsRaw(v)),oracle["probabilities"],name & " probabilities",F)
      if name=="tiny-loss":
        let expected=oracle["loss"][0].getFloat()
        doAssert r.sumLoss>F(0) and abs(float64(r.sumLoss)/expected-1.0)<1e-5
        doAssert r.gradient.basePtr[0]<F(0)
        doAssert abs(float64(r.gradient.basePtr[0])/oracle["dx"][0].getFloat()-1.0)<1e-5
    let t=x.to(F); t.requiresGrad=true
    let y=typedCrossEntropy(t,labs)
    backward(y,onesOf[F]([1]))
    checkArray(ajson(t.grad,1.0/float64(n)),oracle["dx"],name & " CE tracked",F)
    let tracked=x.to(F);tracked.requiresGrad=true
    let extended=typedCrossEntropy(tracked,labs,mean=false,accurateLoss=true)
    backward(extended,onesOf[F]([1]))
    let direct=crossEntropyLogitsRaw(x,labs,accurateLoss=true)
    doAssert extended.basePtr[0]==direct.sumLoss
    doAssert equalMem(tracked.grad.basePtr,direct.gradient.basePtr,x.numel*sizeof(F))
    let u=x.to(F); u.requiresGrad=true
    let z=typedSoftmax(u)
    z.basePtr[0]=F(-3) # cached probabilities independent of returned tensor
    backward(z,dy)
    checkArray(ajson(u.grad),oracle["softmaxDx"],name & " softmax VJP",F)
  let x=onesOf[F]([2,3])
  reject: discard crossEntropyLogitsRaw(x,[0])
  reject: discard crossEntropyLogitsRaw(x,[0,3])
  x.basePtr[5]=F(Inf)
  reject: discard crossEntropyLogitsRaw(x,[0,1])
  let huge=(when F is float64: F(1.6e308) else: F(3e38))
  let ex=emptyOf[F]([1,2]); ex.basePtr[0]=huge; ex.basePtr[1]= -huge
  doAssert crossEntropyLogitsRaw(ex,[0]).sumLoss==F(0)
  reject: discard crossEntropyLogitsRaw(ex,[1])
  reject: discard crossEntropyLogitsRaw(ex,[1],accurateLoss=true)
  reject: discard crossEntropyLogitsRaw(x,[0,1],accurateLoss=true)

proc strict[F:SomeFloat](_:typedesc[F]):ParameterPrecision =
  let d=dtypeOf(F)
  parameterPrecision(d,d,d,d,d)

proc modelCases[F:SomeFloat](_:typedesc[F]) =
  for c in fixture["models"]:
    let ni=c["dims"][0].getInt(); let nh=c["dims"][1].getInt(); let no=c["dims"][2].getInt()
    let shapes = @[@[ni,nh],@[nh],@[nh],@[nh],@[nh,no],@[no]]
    let name=c["name"].getStr()
    let cfg=if name=="sgd": typedSgdConfig(0.03125,0.75,0.0625)
            else: typedAdamWConfig(0.03125,0.75,0.875,0.0009765625,0.0625)
    for mode in [tdmManual,tdmAutograd]:
      var ps:seq[TypedParameter]
      for i in 0..5: ps.add(newTypedParameter("p." & $i,load(c["initial"][i],shapes[i],F),strict(F)))
      let model=newTypedMlp([typedDenseNorm(ps[0],ps[1],ps[2],ps[3],taTanh,0.0009765625),
                             typedDense(ps[4],ps[5])],F)
      let opt=newTypedOptimizer(cfg,model.parameters)
      doAssert model.parameters.len==6
      for i in 0..<c["batches"].len:
        let b=c["batches"][i]
        let n=b["n"].getInt()
        let x=load(b["x"],[n,ni],F)
        var labels:seq[int]
        for j in b["labels"]: labels.add(j.getInt())
        let batch=model.accumulateCrossEntropy(x,labels,mode,8.0,true)
        doAssert batch.status==tbAccepted and batch.samples==n and not batch.logits.requiresGrad
        checkArray(ajson(model.predict(x)),ajson(batch.logits),"normalized inference",F)
        let divisor=8.0*float64(n)
        let row=newJObject()
        row["loss"] = %*[float64(batch.sumLoss)/float64(n)]
        row["logits"]=ajson(batch.logits); row["dx"]=ajson(batch.inputGradient,divisor)
        for k,p in ps: row["grad" & $k]=ajson(p.gradientAs(F),divisor)
        doAssert opt.step(lossScale=8,divisor=float64(n)).status==typedApplied
        for k,p in ps:
          row["weight" & $k]=ajson(p.masterAs(F))
          row["m" & $k]=ajson(opt.momentAs(p,false,F))
          row["step" & $k]= %*[opt.stepCount(p)]
          doAssert opt.stepCount(p)==uint64(i+1) and not p.hasGradient
          if name=="adamw": row["v" & $k]=ajson(opt.momentAs(p,true,F))
        let expected=c["oracle"][i]
        doAssert row.len==expected.len
        for key,ex in expected: checkArray(row[key],ex,name & " " & key,F)
        observations.add(%*{"case":name,"dtype":(if F is float64:"f64" else:"f32"),
          "mode":(if mode==tdmManual:"manual" else:"autograd"),"step":i+1,"values":row})

proc transactions[F:SomeFloat](_:typedesc[F]) =
  let d=strict(F)
  let w=newTypedParameter("w",onesOf[F]([2,3]),d)
  let b=newTypedParameter("b",zerosOf[F]([3]),d)
  let gamma=newTypedParameter("gamma",onesOf[F]([3]),d)
  let beta=newTypedParameter("beta",zerosOf[F]([3]),d)
  let model=newTypedMlp([typedDenseNorm(w,b,gamma,beta)],F)
  let opt=newTypedOptimizer(typedSgdConfig(),model.parameters)
  let x=onesOf[F]([3,2])
  doAssert model.accumulateCrossEntropy(x,[0,1,1]).status==tbAccepted
  let before=opt.typedSnapshot()
  let bad=x.to(F); bad.basePtr[4]=F(NaN)
  for mode in [tdmManual,tdmAutograd]:
    doAssert model.accumulateCrossEntropy(bad,[0,1,1],mode).status==tbNonFinite
    doAssert opt.typedSnapshot()==before
    reject: discard model.accumulateCrossEntropy(x,[0,1,3],mode)
    doAssert opt.typedSnapshot()==before
  reject: discard model.trainCrossEntropyStep(opt,x,[0,1,1]) # pending gradients exist
  for p in model.parameters: p.zeroGrad()
  doAssert model.trainCrossEntropyStep(opt,x,[0,1,1],tdmAutograd).update.status==typedApplied
  # Unequal microbatches normalize by examples, not number of classes.
  doAssert model.accumulateCrossEntropy(x,[0,1,1],tdmManual).status==tbAccepted
  var full:seq[TensorOf[F]]
  for p in model.parameters: full.add(p.gradientAs(F)); p.zeroGrad()
  doAssert model.accumulateCrossEntropy(unsafeSlice(x,0,0,1),[0],tdmManual).status==tbAccepted
  doAssert model.accumulateCrossEntropy(unsafeSlice(x,0,1,3),[1,1],tdmAutograd).status==tbAccepted
  for i,p in model.parameters: checkArray(ajson(p.gradientAs(F)),ajson(full[i]),"microbatch",F)
  let badModel=newTypedMlp([typedDense(w,b,taRelu)],F)
  reject: discard badModel.accumulateCrossEntropy(x,[0,1,1])
  reject: discard newTypedMlp([typedDenseNorm(w,b,gamma,beta,epsilon=0.0)],F)

proc tiedAndMemory[F:SomeFloat](_:typedesc[F]) =
  let ctx=newExecutionContext(threads=1,memoryLimit=2*1024*1024)
  proc run() =
    withContext(ctx):
      let x=emptyOf[F]([3,3])
      for i in 0..<x.numel: x.basePtr[i]=F(i-4)/F(4)
      let view=strided(x)
      let a=onesOf[F]([3]); let b=zerosOf[F]([3])
      let bn=newTypedBatchNorm1d(3,F)
      resetTensorAllocationCount()
      discard typedLayerNormForward(view,a,b,capture=false)
      doAssert tensorAllocationCount()==1
      resetTensorAllocationCount()
      discard typedBatchNormForward(bn,view,a,b,training=false,capture=false)
      doAssert tensorAllocationCount()==1
      resetTensorAllocationCount()
      discard crossEntropyLogitsRaw(view,[1,0,2])
      doAssert tensorAllocationCount()==1
      # Normalization gamma/beta may share one owner, and bias may be frozen.
      let d=strict(F)
      let w=newTypedParameter("w",onesOf[F]([3,3]),d)
      let bias=newTypedParameter("bias",zerosOf[F]([3]),d,false)
      let tied=newTypedParameter("norm",onesOf[F]([3]),d)
      let model=newTypedMlp([typedDenseNorm(w,bias,tied,tied,taTanh)],F)
      let opt=newTypedOptimizer(typedAdamWConfig(),model.parameters)
      doAssert model.parameters.len==3
      let target=zerosOf[F]([3,3])
      doAssert model.accumulateMse(x,target,tdmManual).status==tbAccepted
      let first=tied.gradientAs(F)
      for p in model.parameters: p.zeroGrad()
      doAssert model.accumulateMse(x,target,tdmAutograd).status==tbAccepted
      checkArray(ajson(tied.gradientAs(F)),ajson(first),"tied norm MSE VJP",F)
      doAssert not bias.hasGradient
      doAssert opt.step(divisor=9).status==typedApplied
      doAssert opt.stepCount(tied)==1 and opt.stepCount(bias)==0
  try:
    run()
    doAssert memoryUsed(ctx)==0,"typed norm/logits leaked accounted tensor storage"
  finally: shutdown(ctx)

block finiteDifference:
  let xx=emptyOf[float64]([3,3])
  let g=emptyOf[float64]([3]); let b=onesOf[float64]([3])
  let dy=emptyOf[float64]([3,3])
  for i in 0..<9:
    xx.basePtr[i]=float64((i*7 mod 13)-6)/8.0
    dy.basePtr[i]=float64((i*5 mod 11)-5)/8.0
  for i in 0..<3: g.basePtr[i]=float64(i-1)*0.75
  let eps=0.0009765625
  for bn in [false,true]:
    proc forward(x:TensorF64):TypedNormForward[float64] =
      if bn: typedBatchNormForward(newTypedBatchNorm1d(3,float64,eps),x,g,b)
      else: typedLayerNormForward(x,g,b,eps)
    proc objective(x:TensorF64):float64 =
      let y=forward(x).output
      for i in 0..<9: result+=y.basePtr[i]*dy.basePtr[i]
    let r=forward(xx)
    let derivative=typedNormBackward(r.cache,dy)
    let h=1e-6
    for i in 0..<9:
      let xp=xx.to(float64); let xm=xx.to(float64)
      xp.basePtr[i]+=h; xm.basePtr[i]-=h
      let fd=(objective(xp)-objective(xm))/(2*h)
      doAssert abs(fd-derivative.dx.basePtr[i])<1e-8,"norm finite difference"
# Odd SIMD tails, strided views, near-constant data, and thread/ISA parity.
# Accurate mode may replay extreme rows, but must never expose partial output.
var norm64Obs=newJArray()
proc preciseRows[F:SomeFloat](_:typedesc[F]) =
  for width in [1,3,7,17,65,257,1025]:
    let n=17
    let x=emptyOf[F]([n,width]);let g=emptyOf[F]([width]);let b=emptyOf[F]([width])
    for j in 0..<width:
      g.basePtr[j]=F((j mod 13)-6)/F(7);b.basePtr[j]=F((j mod 11)-5)/F(13)
    for i in 0..<n:
      for j in 0..<width:
        x.basePtr[i*width+j]=if i==0:F(3) elif i==1:F(32)+F((j mod 7)-3)*F(0.00000762939453125)
          else:F(((i*19+j*17) mod 97)-48)/F(37)
    let eps=F(1e-5)
    let refCtx=newExecutionContext(threads=1,backend=backendScalar)
    var baseline,precise:TensorOf[F]
    withContext(refCtx):
      baseline=typedLayerNormForward(x,g,b,eps,false).output
      precise=typedLayerNormForward(x,g,b,eps,false,true).output
    refCtx.shutdown()
    # Fixed independent Decimal85 witness for row 2, feature 0 at width 3.
    # The old separately rounded forward misses the nearest result on x86.
    when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if width==3:
        when F is float64:doAssert cast[uint64](precise.basePtr[6])==0x3fe548bbdb3cef4d'u64
        else:doAssert cast[uint32](precise.basePtr[6])==0x3f2a45df'u32
    for threads in [1,4,8]:
      let ctx=newExecutionContext(threads=threads,backend=backendAuto)
      withContext(ctx):
        let a=typedLayerNormForward(strided(x),g,b,eps,true,true)
        doAssert ajson(a.output)==ajson(precise)
        let dy=onesOf[F](x.shape)
        let grad=typedNormBackwardAccurate(a.cache,dy,residualProjection=true)
        doAssert grad.dx.shape==x.shape
      ctx.shutdown()
    norm64Obs.add(%*{"dtype":(when F is float64:"f64" else:"f32"),"width":width,
      "rows":n,"epsilon":float64(eps),"x":ajson(x),"gamma":ajson(g),"beta":ajson(b),
      "standard":ajson(baseline),"precise":ajson(precise)})
  # Compare exact context budget against standard capture (no promoted
  # activation tensor). Also exercise nonunit gamma/beta strides.
  block:
    let width=65
    let x=onesOf[F]([129,width])
    let ga=onesOf[F]([2*width]);let be=zerosOf[F]([2*width])
    let g=unsafeTensorOf(ga.unsafeStorage,[width],[2],1)
    let b=unsafeTensorOf(be.unsafeStorage,[width],[2],1)
    let legacyCtx=newExecutionContext(threads=4)
    var limit=0
    withContext(legacyCtx):
      block:
        let r=typedLayerNormForward(x,g,b)
        doAssert r.output.basePtr[0]==F(0)
        limit=legacyCtx.memoryPeakUsed
    legacyCtx.shutdown()
    let ctx=newExecutionContext(threads=4,memoryLimit=limit)
    withContext(ctx):
      block:
        let r=typedLayerNormForward(x,g,b,accurateForward=true)
        doAssert r.output.basePtr[0]==F(0)
        doAssert ctx.memoryPeakUsed<=limit
    ctx.shutdown()
  let x=onesOf[F]([2,3]);let g=onesOf[F]([3]);let b=zerosOf[F]([3])
  let giant=(when F is float64:F(1.6e308) else:F(3e38))
  x.basePtr[3]=giant;x.basePtr[4]= -giant
  let r=typedLayerNormForward(x,g,b,accurateForward=true)
  let legacy=typedLayerNormForward(x,g,b)
  when F is float64:doAssert ajson(r.output)==ajson(legacy.output)
  else:doAssert abs(r.output.basePtr[3]-legacy.output.basePtr[3])<=F(1e-6)
  x.basePtr[5]=F(NaN)
  reject:discard typedLayerNormForward(x,g,b,accurateForward=true)
# Lot65: each SIMD lane computes the same residual arithmetic and the
# scalar reduction order is unchanged. Check bits, not a relaxed tolerance.
proc exactSmallNorm[F:SomeFloat](x,y:TensorOf[F]) =
  doAssert x.shape==y.shape
  for i in 0..<x.numel:
    when F is float64:
      doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i]), "small norm FP64 at " & $i
    else:
      doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i]), "small norm FP32 at " & $i

proc smallRows[F:SomeFloat](_:typedesc[F]) =
  var checks=0;var vectorChecks=0
  for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let resolved=resolveBackend(backend)
    if backend in {backendAvx2,backendAvx512,backendNeon} and resolved!=
        (case backend
         of backendAvx2:isaAvx2Fma
         of backendAvx512:isaAvx512Fma
         of backendNeon:isaNeon
         else:isaScalar):continue
    let ctx=newExecutionContext(threads=4,backend=backend)
    withContext(ctx):
      for n in [1,2,4,8,9]:
        for w in [1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,257,513,1025]:
          # Deliberately offset all contiguous inputs by one element; the
          # final tail has no accessible padding in the source storage.
          let xb=emptyOf[F]([n*w+1]);let gb=emptyOf[F]([w+1]);let bb=emptyOf[F]([w+1])
          let x=unsafeTensorOf(xb.unsafeStorage,[n,w],[w,1],1)
          let g=unsafeTensorOf(gb.unsafeStorage,[w],[1],1)
          let b=unsafeTensorOf(bb.unsafeStorage,[w],[1],1)
          for j in 0..<w:
            g.basePtr[j]=F((j mod 17)-8)/F(9)
            b.basePtr[j]=if j mod 7==0: -F(0.0) else:F((j mod 11)-5)/F(13)
          for i in 0..<n:
            for j in 0..<w:
              let v=F(((i*19+j*17) mod 97)-48)/F(37)
              x.basePtr[i*w+j]=case i mod 4
                of 0: F(32)+F((j mod 7)-3)*F(0.00000762939453125)
                of 1: v*F(pow(2.0,float64((j mod 35)-17)))
                of 2: -F(0.0)
                else:v
          let eps=F(1e-5)
          for capture in [false,true]:
            let old=typedLayerNormForward(x,g,b,eps,capture,true,false)
            let fast=typedLayerNormForward(x,g,b,eps,capture,true,true)
            exactSmallNorm(old.output,fast.output)
            if capture:
              let dy=fullOf[F]([n,w],F(0.125))
              let a=typedNormBackwardAccurate(old.cache,dy,residualProjection=true)
              let c=typedNormBackwardAccurate(fast.cache,dy,residualProjection=true)
              exactSmallNorm(a.dx,c.dx);exactSmallNorm(a.dGamma,c.dGamma);exactSmallNorm(a.dBeta,c.dBeta)
            else:doAssert fast.cache==nil
            inc checks
          if n<=8 and accurateNormKernel(F is float64,w)!=accurateNormKernel(F is float64):
            inc vectorChecks
          if w in [7,17,65]:
            let view=strided(x)
            exactSmallNorm(typedLayerNormForward(view,g,b,eps,false,true,false).output,
                           typedLayerNormForward(view,g,b,eps,false,true,true).output)
          if w in [17,65] and n in [1,4]:
            # Force exceptional rows after a complete SIMD group. Results
            # and errors must agree even if the native output was partial.
            x.basePtr[n*w-1]=(when F is float64:F(1.6e308) else:F(3e38))
            exactSmallNorm(typedLayerNormForward(x,g,b,eps,false,true,false).output,
                           typedLayerNormForward(x,g,b,eps,false,true,true).output)
            x.basePtr[n*w-1]=F(NaN)
            reject:discard typedLayerNormForward(x,g,b,eps,false,true,true)
            x.basePtr[n*w-1]=F(1)
            for badIndex in [0,w-2,w-1]:
              let prev=g.basePtr[badIndex]
              g.basePtr[badIndex]=F(NaN)
              let live=ctx.memoryUsed
              reject:discard typedLayerNormForward(x,g,b,eps,false,true,true)
              doAssert ctx.memoryUsed==live
              g.basePtr[badIndex]=prev
              let saved=b.basePtr[badIndex]
              b.basePtr[badIndex]=F(Inf)
              reject:discard typedLayerNormForward(x,g,b,eps,true,true,true)
              doAssert ctx.memoryUsed==live
              b.basePtr[badIndex]=saved
    ctx.shutdown()
  # Context switches and the raw (unvalidated) TLS override must not carry a
  # previously selected native SIMD kernel to a different requested ISA.
  block:
    let saved=threadIsaOverride()
    try:
      setThreadIsaOverride(isaScalar)
      let scalar=accurateNormKernel(F is float64,65,true)
      setThreadIsaOverride((when defined(amd64):isaNeon else:isaAvx512Fma))
      doAssert accurateNormKernel(F is float64,65,true)==scalar
      setThreadIsaOverride(isaScalar)
      doAssert accurateNormKernel(F is float64,65,true)==scalar
    finally:
      if saved.enabled:setThreadIsaOverride(saved.isa)
      else:clearThreadIsaOverride()
  when (defined(amd64) or defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)) and not defined(nimmlForceScalar):
    if resolveBackend(backendAuto)!=isaScalar:doAssert vectorChecks>0
  echo "Lot65 bitwise output/cache VJP: ",checks," comparisons; SIMD configurations: ",vectorChecks

# Lot66: compare uncached legacy with generalized dispatch on both
# sides of the row and worker-admission boundaries.
proc normDispatchBoundaries[F:SomeFloat](_:typedesc[F]) =
  var comparisons=0
  for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    if backend in {backendAvx2,backendAvx512,backendNeon} and resolveBackend(backend)!=
        (case backend
         of backendAvx2:isaAvx2Fma
         of backendAvx512:isaAvx512Fma
         of backendNeon:isaNeon
         else:isaScalar):continue
    let ctx=newExecutionContext(threads=4,backend=backend)
    withContext(ctx):
      for n in [7,8,9,10,16,32,64,128]:
        for w in [3,16,17,65,1023,1024,1025,1026]:
          let x=emptyOf[F]([n,w]);let g=onesOf[F]([w]);let b=zerosOf[F]([w])
          for j in 0..<x.numel:x.basePtr[j]=F((j mod 97)-48)/F(37)
          for capture in [false,true]:
            let old=typedLayerNormForward(x,g,b,capture=capture,accurateForward=true,preciseSmallRows=false)
            let fast=typedLayerNormForward(x,g,b,capture=capture,accurateForward=true)
            let narrow=typedLayerNormForward(x,g,b,capture=capture,accurateForward=true,preferAvx2Norm32=true)
            let extended=typedLayerNormForward(x,g,b,capture=capture,accurateForward=true,extendPreciseNormRows=true)
            let extendedNarrow=typedLayerNormForward(x,g,b,capture=capture,accurateForward=true,preferAvx2Norm32=true,extendPreciseNormRows=true)
            exactSmallNorm(old.output,fast.output)
            exactSmallNorm(old.output,narrow.output)
            exactSmallNorm(fast.output,extended.output)
            exactSmallNorm(fast.output,extendedNarrow.output)
            if not capture:doAssert extended.cache==nil and extendedNarrow.cache==nil
            if capture and n in [7,9,16,128] and w in [17,1025]:
              let dy=fullOf[F]([n,w],F(0.125))
              let a=typedNormBackwardAccurate(old.cache,dy,residualProjection=true)
              let z=typedNormBackwardAccurate(narrow.cache,dy,residualProjection=true)
              exactSmallNorm(a.dx,z.dx);exactSmallNorm(a.dGamma,z.dGamma);exactSmallNorm(a.dBeta,z.dBeta)
              for cache in [extended.cache,extendedNarrow.cache]:
                let ext=typedNormBackwardAccurate(cache,dy,residualProjection=true)
                exactSmallNorm(a.dx,ext.dx);exactSmallNorm(a.dGamma,ext.dGamma);exactSmallNorm(a.dBeta,ext.dBeta)
            inc comparisons
      let wideKernel=accurateNormKernel(F is float64,65,true,false)
      let narrowKernel=accurateNormKernel(F is float64,65,true,true)
      if F is float64 or backend!=backendAuto or not orderedTuningAllowed() or ctx.isa!=isaAvx512Fma:
        doAssert narrowKernel==wideKernel
      else:
        let saved=threadIsaOverride()
        try:
          setThreadIsaOverride(isaAvx2Fma)
          doAssert narrowKernel==accurateNormKernel(false,65,true,false)
          doAssert narrowKernel!=wideKernel
        finally:
          if saved.enabled:setThreadIsaOverride(saved.isa)
          else:clearThreadIsaOverride()
    ctx.shutdown()
  let saved=threadIsaOverride()
  try:
    for requested in [isaScalar,isaAvx512Fma,isaNeon,isaAvx2Fma,isaSve,isaScalar,isaAvx512Fma]:
      setThreadIsaOverride(requested)
      doAssert cachedKernelIsa(activeIsa())==resolveForcedIsa(requested)
      doAssert cachedKernelIsa(activeIsa())==resolveForcedIsa(requested)
  finally:
    if saved.enabled:setThreadIsaOverride(saved.isa)
    else:clearThreadIsaOverride()
  echo "Lot66 dispatch boundary and narrow policy parity: ",comparisons
  echo "Lot67 extended row and extended narrow parity: ",comparisons*2

# Lot67: extended admission is safe on noncontiguous views and when a
# later worker rejects a native row. Use both sides of the work threshold.
proc extendedNormReplay[F:SomeFloat](_:typedesc[F]) =
  for n in [9,32]:
    let w=257
    let ctx=newExecutionContext(threads=4)
    withContext(ctx):
      # Offset each contiguous buffer; odd width leaves a real scalar tail.
      let xb=emptyOf[F]([n*w+1]);let gb=emptyOf[F]([w+1]);let bb=emptyOf[F]([w+1])
      let x=unsafeTensorOf(xb.unsafeStorage,[n,w],[w,1],1)
      let g=unsafeTensorOf(gb.unsafeStorage,[w],[1],1)
      let b=unsafeTensorOf(bb.unsafeStorage,[w],[1],1)
      for j in 0..<w:
        g.basePtr[j]=F(1);b.basePtr[j]=F(0)
      for i in 0..<n:
        for j in 0..<w:
          x.basePtr[i*w+j]=if i mod 2==0:F(32)+F((j mod 7)-3)*F(0.00000762939453125)
            else:F(((i*19+j*17) mod 97)-48)/F(37)
      exactSmallNorm(typedLayerNormForward(x,g,b,capture=false,accurateForward=true).output,
        typedLayerNormForward(x,g,b,capture=false,accurateForward=true,extendPreciseNormRows=true).output)
      let view=strided(x)
      let old=typedLayerNormForward(view,g,b,capture=false,accurateForward=true)
      let ext=typedLayerNormForward(view,g,b,capture=false,accurateForward=true,extendPreciseNormRows=true)
      exactSmallNorm(old.output,ext.output)
      # FP64 exceeds the conservative native DD range. Both paths replay
      # the entire operation through the same scaled implementation.
      when F is float64:
        x.basePtr[n*w-1]=F(1.6e308)
        exactSmallNorm(typedLayerNormForward(x,g,b,capture=false,accurateForward=true).output,
          typedLayerNormForward(x,g,b,capture=false,accurateForward=true,extendPreciseNormRows=true).output)
      x.basePtr[n*w-1]=F(NaN)
      reject:discard typedLayerNormForward(x,g,b,accurateForward=true,extendPreciseNormRows=true)
      x.basePtr[n*w-1]=F(1)
      for j in [0,w-1]:
        g.basePtr[j]=F(Inf)
        let live=ctx.memoryUsed
        reject:discard typedLayerNormForward(x,g,b,accurateForward=true,extendPreciseNormRows=true)
        doAssert ctx.memoryUsed==live
        g.basePtr[j]=F(1)
      exactSmallNorm(typedLayerNormForward(x,g,b,capture=false,accurateForward=true).output,
        typedLayerNormForward(x,g,b,capture=false,accurateForward=true,extendPreciseNormRows=true).output)
    ctx.shutdown()
  echo "Lot67 extended row replay and validation PASS"

preciseRows(float32);preciseRows(float64)
smallRows(float32);smallRows(float64)
normDispatchBoundaries(float32);normDispatchBoundaries(float64)
extendedNormReplay(float32);extendedNormReplay(float64)
if paramCount()>0:writeFile(paramStr(1) & ".norm64.json",$norm64Obs & "\n")
normCases(float32); normCases(float64)
logitCases(float32); logitCases(float64)
modelCases(float32); modelCases(float64)
transactions(float32); transactions(float64)
tiedAndMemory(float32); tiedAndMemory(float64)
# Frozen forward cache: xhat=0, invStd=1, gamma=1. The mean is
# 1+ulp/3, which cannot be stored as a single FP64 value. Reference is
# analytic (exact dyadic input, rational division), no adjusted tolerance.
proc meanResidualWitness[F:SomeFloat](_:typedesc[F]) =
  let delta=F(pow(2.0,(when F is float64: -52.0 else: -23.0)))
  let x=zerosOf[F]([1,3]);let gamma=onesOf[F]([3]);let beta=zerosOf[F]([3])
  let dy=onesOf[F]([1,3]);dy.basePtr[0]+=delta
  let fw=typedLayerNormForward(x,gamma,beta,epsilon=F(1))
  let legacy=typedNormBackward(fw.cache,dy)
  let precise=typedNormBackwardAccurate(fw.cache,dy,residualProjection=true)
  let expected=[F(2)*delta/F(3),-delta/F(3),-delta/F(3)]
  for i in 0..<3:
    # The low quotient itself is binary64, so one last-bit rounding of
    # the rational result is permitted. Legacy loses the entire component.
    when F is float64:
      let got=cast[uint64](precise.dx.basePtr[i])
      let want=cast[uint64](expected[i])
      doAssert max(got,want)-min(got,want)<=1
    else:doAssert precise.dx.basePtr[i]==expected[i]
    doAssert precise.dGamma.basePtr[i]==F(0)
    doAssert precise.dBeta.basePtr[i]==dy.basePtr[i]
  doAssert legacy.dx.basePtr[1]==F(0)
  echo "Frozen normalization projection ",(when F is float64:"FP64" else:"FP32"),
    ": rounded=",legacy.dx.basePtr[1]," precise=",precise.dx.basePtr[1]," exact=",expected[1]
meanResidualWitness(float32)
meanResidualWitness(float64)
if paramCount()>0: writeFile(paramStr(1),$observations & "\n")
echo "PASS typed norm/logits: FP32 values=",checked32," max_abs=",max32,
  "; FP64 values=",checked64," max_abs=",max64,
  "; stable offsets/extremes, strided, running-state rollback, manual/autograd, SGD/AdamW, microbatches, FD, memory"
