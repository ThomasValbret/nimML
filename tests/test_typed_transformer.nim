import std/[json, math, os, tables]
import nimml/core/[tensor, dtype, token_ids, alloc]
import nimml/nn/typed_transformer
import nimml/optim/typed_optimizer
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/backend/precision/ordered_attention
import nimml/ops/typed_attention

let cases=parseFile("tests/fixtures/typed_transformer.json")
var obs=newJArray()
var counts:array[2,int]
var maxima:array[2,float64]
var gradCounts:array[2,int]
var gradAbs,gradNativeAbs,gradMax,gradNativeMax:array[2,float64]

template reject(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

proc ints(j:JsonNode):seq[int] =
  for n in j: result.add(n.getInt())

proc load[F:SomeFloat](j:JsonNode; shape:openArray[int]; _:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](shape)
  doAssert j.len==result.numel
  for i in 0..<j.len: result.basePtr[i]=F(j[i].getFloat())

proc asJson[F:SomeFloat](t:TensorOf[F]):JsonNode =
  result=newJArray()
  var cur=newTensorReadCursor(t)
  for i in 0..<t.numel: result.add(%float64(nextTensorValue(cur)))

proc check[F:SomeFloat](t:TensorOf[F]; oracle:JsonNode; name:string) =
  let actual=asJson(t)
  doAssert actual.len==oracle.len,name
  const idx=(when F is float64: 1 else: 0)
  const tol=(when F is float64: 2e-10 else: 8e-5)
  for i in 0..<actual.len:
    let a=actual[i].getFloat(); let e=oracle[i].getFloat()
    let err=abs(a-e)
    doAssert classify(a) notin {fcNan,fcInf,fcNegInf} and err<=tol*max(1.0,abs(e)),
      name & " @" & $i & ": " & $a & " != " & $e
    inc counts[idx]; maxima[idx]=max(maxima[idx],err)

proc strided[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  let b=x.shape[0];let t=x.shape[1];let d=x.shape[2]
  let backing=emptyOf[F]([b,d,t+1])
  for i in 0..<b:
    for j in 0..<t:
      for z in 0..<d:backing.basePtr[(i*d+z)*(t+1)+j+1]=x.basePtr[(i*t+j)*d+z]
  unsafeTensorOf(backing.unsafeStorage,x.shape,[d*(t+1),1,t+1],1)

proc build[F:SomeFloat](c:JsonNode;_:typedesc[F]; accumulation=tgaCompensated):
    tuple[model:TypedLanguageModel[F],stack:TypedTransformer[F]] =
  var owners=initTable[string,TypedParameter]()
  let dt=dtypeOf(F);let pp=parameterPrecision(dt,dt,dt,dt,dt)
  for key,s in c["params"]:
    owners[key]=newTypedParameter(key,load(s["values"],ints(s["shape"]),F),pp,s["trainable"].getBool())
  proc owner(n:JsonNode):TypedParameter =
    if n.kind==JNull:nil else:owners[n.getStr()]
  proc aff(n:JsonNode):TypedAffineSpec = typedAffine(owner(n["weight"]),owner(n["bias"]))
  proc nor(n:JsonNode):TypedNormSpec = typedNorm(owner(n["gamma"]),owner(n["beta"]))
  var blocks:seq[TypedTransformerBlockSpec]
  for s in c["blocks"]:
    blocks.add(TypedTransformerBlockSpec(norm1:nor(s["norm1"]),norm2:nor(s["norm2"]),
      q:aff(s["q"]),k:aff(s["k"]),v:aff(s["v"]),outProj:aff(s["outProj"]),
      ffIn:aff(s["ffIn"]),ffOut:aff(s["ffOut"])))
  let p=c["config"]
  let cfg=typedTransformerConfig(p["d"].getInt(),p["heads"].getInt(),p["hidden"].getInt(),
    kvHeads=p["kvHeads"].getInt(),causal=p["causal"].getBool(),window=p["window"].getInt(),
    epsilon=p["epsilon"].getFloat(),ropeBase=p["ropeBase"].getFloat(),
    activation=(if p["activation"].getStr()=="gelu":tfaGelu else:tfaRelu),gradientAccumulation=accumulation)
  result.model=newTypedLanguageModel(cfg,16,owner(c["embedding"]),blocks,nor(c["finalNorm"]),
    aff(c["head"]),F,tieEmbeddings=c["tied"].getBool())
  result.stack=newTypedTransformer(cfg,blocks,F)

proc qualify[F:SomeFloat](_:typedesc[F]) =
  for c in cases:
    let name=c["name"].getStr();let b=c["b"].getInt();let t=c["t"].getInt()
    let v=c["vocab"].getInt();let d=c["config"]["d"].getInt()
    let raw=ints(c["ids"]);let ids=tokenIds([b,t],raw)
    let labels=tokenIds([b,t],ints(c["labels"]))
    let (m,stack)=build(c,F)
    let r=c["oracle"];let sr=c["stackOracle"]
    let pred=m.predict(ids)
    check(pred,r["output"],name & " LM inference")
    let loss=m.accumulateLanguageLoss(ids,labels)
    doAssert loss.accepted and loss.tokens==b*t
    check(loss.logits,r["output"],name & " LM train output")
    check(fullOf[F]([1],loss.sumLoss),%*[r["loss"]],name & " loss")
    var grads=newJObject()
    for p in m.parameters:
      if p.isTrainable:
        doAssert p.hasGradient
        let g=p.gradientAs(F)
        check(g,r["grads"][p.stableKey],name & " LM " & p.stableKey)
        grads[p.stableKey]=asJson(g)
      else: doAssert not p.hasGradient
      p.zeroGrad()
    let native=build(c,F,tgaNative).model
    doAssert native.accumulateLanguageLoss(ids,labels).accepted
    var nativeGrads=newJObject()
    const idx=(when F is float64:1 else:0)
    const tol=(when F is float64:2e-10 else:8e-5)
    for p in native.parameters:
      if p.isTrainable:
        let g=asJson(p.gradientAs(F));nativeGrads[p.stableKey]=g
        let expected=r["grads"][p.stableKey];let compensated=grads[p.stableKey]
        for i in 0..<g.len:
          let e=expected[i].getFloat()
          let ea=abs(compensated[i].getFloat()-e);let eb=abs(g[i].getFloat()-e)
          doAssert eb<=tol*max(1.0,abs(e))
          inc gradCounts[idx];gradAbs[idx]+=ea;gradNativeAbs[idx]+=eb
          gradMax[idx]=max(gradMax[idx],ea);gradNativeMax[idx]=max(gradNativeMax[idx],eb)
    obs.add(%*{"name":name,"dtype":(when F is float64:"f64" else:"f32"),
      "output":asJson(pred),"loss":float64(loss.sumLoss),"grads":grads,"nativeGradients":nativeGrads})
    doAssert m.accumulateLanguageLoss(ids,labels,lossScale=2.0).accepted
    doAssert m.accumulateLanguageLoss(ids,labels).accepted
    for p in m.parameters:
      if p.isTrainable:
        var scaled=newJArray()
        for value in r["grads"][p.stableKey]:scaled.add(%(3.0*value.getFloat()))
        check(p.gradientAs(F),scaled,name & " scaled accumulation " & p.stableKey)
      else:doAssert not p.hasGradient
      p.zeroGrad()
    let x=load(c["x"],[b,t,d],F);let dy=load(c["dy"],[b,t,d],F)
    for views in [false,true]:
      let input=if views:strided(x) else:x
      let g=if views:strided(dy) else:dy
      check(stack.predict(input),sr["output"],name & " stack")
      let res=stack.accumulateTransformerGradient(input,g)
      doAssert res.accepted
      check(res.output,sr["output"],name & " stack train")
      check(res.inputGradient,sr["dx"],name & " stack dx")
      for p in stack.parameters:
        if p.isTrainable:check(p.gradientAs(F),sr["grads"][p.stableKey],name & " stack " & p.stableKey)
        else:doAssert not p.hasGradient
      let o=newTypedOptimizer(typedAdamWConfig(),m.parameters)
      let before=m.typedLanguageCheckpoint(o)
      let bad=dy.to(F);bad.basePtr[0]=F(NaN)
      doAssert not stack.accumulateTransformerGradient(input,bad).accepted
      doAssert m.typedLanguageCheckpoint(o)==before
      for p in m.parameters:p.zeroGrad()
    let row=raw[0..<t]
    let dense=m.predict(tokenIds(row))
    let cfg=m.config
    let layers=c["blocks"].len
    for page in [1,2,4]:
      let bytes=layers*((t+min(page,t)-1) div min(page,t))*min(page,t)*2*cfg.kvHeads*(d div cfg.heads)*sizeof(F)
      let s=newTypedGenerationSession(m,t,pageSize=page,maxPayloadBytes=bytes)
      reject:discard newTypedGenerationSession(m,t,pageSize=page,maxPayloadBytes=bytes-1)
      doAssert s.sessionStats.allocatedBytes==0 and s.sessionStats.reservedBytes==bytes
      check(s.appendTypedTokens(row[0..0],allLogits=true),asJson(unsafeSlice(dense,1,0,1)),name & " prefill")
      let saved=s.sessionStats;let savedLogits=asJson(s.sessionLogits)
      reject:discard s.appendTypedTokens([v])
      doAssert s.sessionStats==saved and asJson(s.sessionLogits)==savedLogits
      let chunk=s.appendTypedTokens(row[1..^1],allLogits=true)
      check(chunk,asJson(unsafeSlice(dense,1,1,t)),name & " chunk")
      check(s.sessionLogits,asJson(unsafeSlice(dense,1,t-1,t)),name & " last")
      doAssert s.sessionStats.tokens==t and s.sessionStats.allocatedBytes==bytes
      doAssert s.sessionStats.pages==layers*((t+min(page,t)-1) div min(page,t))
      reject:discard s.appendTypedTokens([0])
      let independent=s.sessionLogits;independent.basePtr[0]=F(123)
      doAssert s.sessionLogits.basePtr[0]!=F(123)
    let testSession=newTypedGenerationSession(m,t+2,pageSize=1)
    discard testSession.appendTypedTokens(row)
    var best=0
    let last=testSession.sessionLogits
    for i in 1..<v:
      if last.basePtr[i]>last.basePtr[best]:best=i
    let eos=newTypedGenerationSession(m,t+2,eos=best)
    discard eos.appendTypedTokens(row)
    doAssert int(eos.generateTypedNext())==best and eos.sessionStats.finished
    reject:discard eos.generateTypedNext()
    let sampling=typedLanguageSampling(temperature=0.8,topK=4,topP=0.9)
    let a=newTypedGenerationSession(m,t+3,seed=17,sampling=sampling)
    let z=newTypedGenerationSession(m,t+3,seed=17,sampling=sampling)
    discard a.appendTypedTokens(row);discard z.appendTypedTokens(row)
    let rngStats=a.sessionStats
    let tiny=newExecutionContext(threads=1,memoryLimit=1)
    var rngFailed=false
    try:
      withContext(tiny):discard a.generateTypedNext()
    except MemoryLimitError:rngFailed=true
    doAssert rngFailed and a.sessionStats==rngStats and a.sessionTokens==z.sessionTokens
    doAssert tiny.memoryUsed==0
    tiny.shutdown()
    for i in 0..<3:doAssert a.generateTypedNext()==z.generateTypedNext()
    # Find the actual peak of a successful incremental append, then force
    # failure immediately below it. A two-layer case exercises late rollback.
    let probe=newTypedGenerationSession(m,t+2,pageSize=1)
    discard probe.appendTypedTokens(row[0..0])
    let large=newExecutionContext(threads=1,memoryLimit=1_000_000)
    withContext(large):discard probe.appendTypedTokens(row[1..^1])
    let peak=large.memoryPeakUsed
    doAssert peak>1
    large.shutdown()
    let rollback=newTypedGenerationSession(m,t+2,pageSize=1)
    discard rollback.appendTypedTokens(row[0..0])
    let oldStats=rollback.sessionStats;let oldTokens=rollback.sessionTokens
    let oldLast=asJson(rollback.sessionLogits)
    let small=newExecutionContext(threads=1,memoryLimit=peak-1)
    var failed=false
    try:
      withContext(small):discard rollback.appendTypedTokens(row[1..^1])
    except MemoryLimitError:failed=true
    doAssert failed and rollback.sessionStats==oldStats and rollback.sessionTokens==oldTokens
    doAssert asJson(rollback.sessionLogits)==oldLast and small.memoryUsed==0
    small.shutdown()
    discard rollback.appendTypedTokens(row[1..^1])
    check(rollback.sessionLogits,asJson(unsafeSlice(dense,1,t-1,t)),name & " retry")
    # Checkpoint includes pending gradients and optimizer state. Resuming
    # both branches after a step must give the same coefficient bits.
    let o=newTypedOptimizer(typedAdamWConfig(),m.parameters)
    doAssert m.accumulateLanguageLoss(ids,labels).accepted
    let snap=m.typedLanguageCheckpoint(o)
    let restored=restoreTypedLanguageCheckpoint(parseJson($snap),F)
    doAssert restored.model.typedLanguageCheckpoint(restored.optimizer)==snap
    reject:discard restoreTypedLanguageCheckpoint(snap, (when F is float64:float32 else:float64))
    let legacy=parseJson($snap)
    legacy["config"].delete("gradientAccumulation")
    doAssert restoreTypedLanguageCheckpoint(legacy,F).model.config.gradientAccumulation==tgaNative
    let badPolicy=parseJson($snap)
    badPolicy["config"]["gradientAccumulation"] = %9
    reject:discard restoreTypedLanguageCheckpoint(badPolicy,F)
    let corrupt=parseJson($snap)
    corrupt["config"]["window"] = %"zero"
    reject:discard restoreTypedLanguageCheckpoint(corrupt,F)
    doAssert o.step(divisor=float64(b*t)).status==typedApplied
    doAssert restored.optimizer.step(divisor=float64(b*t)).status==typedApplied
    doAssert m.typedLanguageCheckpoint(o)==restored.model.typedLanguageCheckpoint(restored.optimizer)
    let step1=m.trainTypedLanguageStep(o,ids,labels,lossScale=4.0)
    let step2=restored.model.trainTypedLanguageStep(restored.optimizer,ids,labels,lossScale=4.0)
    doAssert step1.batch.accepted and step1.update.status==typedApplied
    doAssert step2.batch.accepted and step2.update.status==typedApplied
    doAssert m.typedLanguageCheckpoint(o)==restored.model.typedLanguageCheckpoint(restored.optimizer)
    let stale=testSession.sessionStats
    reject:discard testSession.appendTypedTokens([0])
    reject:discard testSession.sessionLogits
    doAssert testSession.sessionStats==stale
    echo name," ",dtypeOf(F)," transactional cache peak=",peak," bytes, checkpoint verified"

proc qualifyGradientRows[F:SomeFloat](_:typedesc[F]) =
  let big=(when F is float64:F(18014398509481984.0) else:F(33554432.0))
  let huge=(when F is float64:F(1e308) else:F(3e38))
  # Both ordinary cancellation and scaled-overflow replay; odd feature
  # width, offsets, tail and transpose fallback.
  let backing=emptyOf[F]([3*68+1])
  let g=unsafeTensorOf(backing.unsafeStorage,[3,67],[68,1],1)
  for z in 0..<67:
    g.basePtr[z]=big;g.basePtr[68+z]=F(1);g.basePtr[136+z]= -big
  g.basePtr[0]=huge;g.basePtr[68]=huge;g.basePtr[136]= -huge
  let stridedBacking=emptyOf[F]([67,3])
  for i in 0..<3:
    for z in 0..<67:stridedBacking.basePtr[z*3+i]=g.basePtr[i*68+z]
  let strided=unsafeTranspose(stridedBacking)
  for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let ctx=newExecutionContext(threads=1,backend=backend)
    withContext(ctx):
      let sum=gradientRowSum(g);let refSum=gradientRowSum(strided)
      doAssert sum.basePtr[0]==huge and asJson(sum)==asJson(refSum)
      for z in 1..<67:doAssert sum.basePtr[z]==F(1)
      # A tied-head prior +big and repeated lookup 1,-big must recover 1.
      # Disjoint token 1 has a single contribution; token 2 is untouched.
      let input=emptyOf[F]([3,67])
      for z in 0..<67:
        input.basePtr[z]=F(1);input.basePtr[67+z]=F(5);input.basePtr[134+z]= -big
      for mode in [tgaCompensated,tgaNative]:
        let dst=fullOf[F]([3,67],F(2))
        for z in 0..<67:dst.basePtr[z]=big
        let refDst=dst.to(F)
        let ids=[TokenId(0),TokenId(1),TokenId(0)]
        accumulateEmbeddingRows(dst,input,ids,mode)
        let tr=emptyOf[F]([67,3])
        for i in 0..<3:
          for z in 0..<67:tr.basePtr[z*3+i]=input.basePtr[i*67+z]
        accumulateEmbeddingRows(refDst,unsafeTranspose(tr),ids,mode)
        doAssert asJson(dst)==asJson(refDst)
        for z in 0..<67:
          doAssert dst.basePtr[z]==(if mode==tgaCompensated:F(1) else:F(0))
          doAssert dst.basePtr[67+z]==F(7) and dst.basePtr[134+z]==F(2)
        let before=asJson(dst)
        reject:accumulateEmbeddingRows(dst,input,[TokenId(0),TokenId(1),TokenId(3)],mode)
        doAssert asJson(dst)==before
      let overflow=fullOf[F]([3,67],huge)
      let scratch=zerosOf[F]([1,67])
      reject:accumulateEmbeddingRows(scratch,overflow,[TokenId(0),TokenId(0),TokenId(0)])
    ctx.shutdown()
  echo "Ordered bias overflow replay and compensated tied embedding scatter ",dtypeOf(F)," PASS"


qualify(float32)
qualify(float64)
qualifyGradientRows(float32)
qualifyGradientRows(float64)
for i in 0..1:
  echo "LM gradient policy FP",(if i==0:32 else:64)," n=",gradCounts[i],
    " native MAE=",gradNativeAbs[i]/float64(gradCounts[i])," compensated MAE=",gradAbs[i]/float64(gradCounts[i]),
    " native max=",gradNativeMax[i]," compensated max=",gradMax[i]
for i in 0..1:echo "FP",(if i==0:32 else:64)," values: ",counts[i],", max abs error: ",maxima[i]
if paramCount()>0:writeFile(paramStr(1),$obs & "\n")
