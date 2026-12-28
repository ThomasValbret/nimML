import std/[json, math, os, tables]
import nimml/core/[tensor, dtype, token_ids, alloc]
import nimml/nn/typed_transformer
import nimml/optim/typed_optimizer
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/parallel/pool
import nimml/backend/precision/[ordered_attention,ordered_contract]
import nimml/ops/[typed_attention,typed_reduce]

let cases=parseFile("tests/fixtures/typed_transformer.json")
var obs=newJArray()
when defined(nimmlOperatorTrace):
  var operatorObs=newJArray()
when defined(nimmlOperatorTrace63):
  var forwardObs=newJArray()
  var norm64Obs=newJArray()
when defined(nimmlOperatorTrace64):
  var stages64Obs=newJArray()
  var sites64Obs=newJArray()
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

proc build[F:SomeFloat](c:JsonNode;_:typedesc[F]; accumulation=tgaCompensated;products=tgpRounded;forwardAccurate=false;normAccurate=false;normSite=0;tuning=tbtAdaptive;legacyNorm=false;preferAvx2Norm32=false;extendPreciseNormRows=false;accurateLoss=false):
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
    activation=(if p["activation"].getStr()=="gelu":tfaGelu else:tfaRelu),gradientAccumulation=accumulation,gradientProducts=products,accurateForwardAffine=forwardAccurate,accurateForwardNorm=normAccurate,accurateForwardNormSite=normSite,attentionBackwardTuning=tuning,legacyPreciseNormKernel=legacyNorm,preferAvx2Norm32=preferAvx2Norm32,extendPreciseNormRows=extendPreciseNormRows,accurateLoss=accurateLoss)
  result.model=newTypedLanguageModel(cfg,16,owner(c["embedding"]),blocks,nor(c["finalNorm"]),
    aff(c["head"]),F,tieEmbeddings=c["tied"].getBool())
  if normSite<=2*blocks.len:result.stack=newTypedTransformer(cfg,blocks,F)

proc traceJson[F:SomeFloat](batch:TypedLanguageBatch[F]):JsonNode =
  result=newJArray()
  for stage in batch.biasAdjoints:
    result.add(%*{"key":stage.key,"shape":stage.upstream.shape,"upstream":asJson(stage.upstream)})

when defined(nimmlOperatorTrace):
  proc recordOperators[F:SomeFloat](name,policy:string;batch:TypedLanguageBatch[F];blocks:int) =
    when defined(nimmlOperatorTrace64):doAssert batch.operatorAdjoints.len==4+29*blocks
    elif defined(nimmlOperatorTrace63):doAssert batch.operatorAdjoints.len==4+28*blocks
    else:doAssert batch.operatorAdjoints.len==1+7*blocks
    var records=newJArray()
    for stage in batch.operatorAdjoints:
      var inputs,outputs=newJArray()
      for t in stage.inputs:inputs.add(%*{"shape":t.shape,"values":asJson(t)})
      for t in stage.outputs:outputs.add(%*{"shape":t.shape,"values":asJson(t)})
      when defined(nimmlOperatorTrace64):
        if stage.kind=="attentionStages64":
          stages64Obs.add(%*{"name":name,"policy":policy,"key":stage.key,"inputs":inputs,"outputs":outputs})
          continue
      records.add(%*{"key":stage.key,"kind":stage.kind,"inputs":inputs,"outputs":outputs})
    operatorObs.add(%*{"name":name,"policy":policy,"records":records})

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
    let loss=m.accumulateLanguageLoss(ids,labels,captureBiasAdjoints=(F is float64),captureOperatorAdjoints=(defined(nimmlOperatorTrace) and F is float64))
    doAssert loss.accepted and loss.tokens==b*t
    when defined(nimmlOperatorTrace) and F is float64:recordOperators(name,"tgpRounded",loss,c["blocks"].len)
    when F is float64:doAssert loss.biasAdjoints.len>0
    else:doAssert loss.biasAdjoints.len==0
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
    let accurate=build(c,F,products=tgpAccurate).model
    let preciseLoss=accurate.accumulateLanguageLoss(ids,labels,captureBiasAdjoints=(F is float64),captureOperatorAdjoints=(defined(nimmlOperatorTrace) and F is float64))
    doAssert preciseLoss.accepted
    when defined(nimmlOperatorTrace) and F is float64:recordOperators(name,"tgpAccurate",preciseLoss,c["blocks"].len)
    doAssert asJson(preciseLoss.logits)==asJson(pred)
    var accurateGrads=newJObject()
    for p in accurate.parameters:
      if p.isTrainable:
        let g=p.gradientAs(F)
        check(g,r["grads"][p.stableKey],name & " accurate VJP " & p.stableKey)
        accurateGrads[p.stableKey]=asJson(g)
    let preciseOpt=newTypedOptimizer(typedAdamWConfig(),accurate.parameters)
    let preciseState=accurate.typedLanguageCheckpoint(preciseOpt)
    doAssert restoreTypedLanguageCheckpoint(preciseState,F).model.config.gradientProducts==tgpAccurate
    var badProducts=parseJson($preciseState)
    badProducts["config"]["gradientProducts"] = %9
    reject: discard restoreTypedLanguageCheckpoint(badProducts,F)
    var oldProducts=parseJson($preciseState)
    oldProducts["config"].delete("gradientProducts")
    doAssert restoreTypedLanguageCheckpoint(oldProducts,F).model.config.gradientProducts==tgpRounded
    var traces=newJObject()
    traces["tgpRounded"]=traceJson(loss)
    traces["tgpAccurate"]=traceJson(preciseLoss)
    var ablations=newJObject()
    for policy in [tgpAffineOnly,tgpNormOnly,tgpNormResidual,tgpAccurateResidual]:
      let isolated=build(c,F,products=policy).model
      let isolatedLoss=isolated.accumulateLanguageLoss(ids,labels,captureBiasAdjoints=(F is float64),captureOperatorAdjoints=(defined(nimmlOperatorTrace) and F is float64))
      doAssert isolatedLoss.accepted and asJson(isolatedLoss.logits)==asJson(pred)
      when defined(nimmlOperatorTrace) and F is float64:recordOperators(name,$policy,isolatedLoss,c["blocks"].len)
      var isolatedGrads=newJObject()
      for p in isolated.parameters:
        if p.isTrainable:
          let g=p.gradientAs(F)
          check(g,r["grads"][p.stableKey],name & " " & $policy & " " & p.stableKey)
          isolatedGrads[p.stableKey]=asJson(g)
      ablations[$policy]=isolatedGrads
      traces[$policy]=traceJson(isolatedLoss)
      if policy in {tgpNormResidual,tgpAccurateResidual}:
        let opt=newTypedOptimizer(typedAdamWConfig(),isolated.parameters)
        doAssert restoreTypedLanguageCheckpoint(isolated.typedLanguageCheckpoint(opt),F).model.config.gradientProducts==policy
    # Opt-in prototype: all affine forward contractions use the existing
    # product-residual native path. Everything else, including optimizer
    # policy, stays identical to accurateResidual.
    let forwardModel=build(c,F,products=tgpAccurateResidual,forwardAccurate=true).model
    let fw=forwardModel.accumulateLanguageLoss(ids,labels)
    doAssert fw.accepted and asJson(fw.logits)==asJson(forwardModel.predict(ids))
    check(fw.logits,r["output"],name & " accurate forward logits")
    check(fullOf[F]([1],fw.sumLoss),%*[r["loss"]],name & " accurate forward loss")
    when defined(nimmlOperatorTrace63):
      var fwGrads=newJObject()
    for p in forwardModel.parameters:
      if p.isTrainable:
        let g=p.gradientAs(F)
        check(g,r["grads"][p.stableKey],name & " accurate forward " & p.stableKey)
        when defined(nimmlOperatorTrace63):fwGrads[p.stableKey]=asJson(g)
      else:doAssert not p.hasGradient
    let fwOpt=newTypedOptimizer(typedAdamWConfig(),forwardModel.parameters)
    let fwState=forwardModel.typedLanguageCheckpoint(fwOpt)
    let fwResume=restoreTypedLanguageCheckpoint(fwState,F)
    let fwRestored=fwResume.model
    doAssert fwRestored.config.accurateForwardAffine and asJson(fwRestored.predict(ids))==asJson(fw.logits)
    let fwRow=raw[0..<t]
    let fwDense=fwRestored.predict(tokenIds(fwRow))
    for page in [1,2,4]:
      let sess=newTypedGenerationSession(fwRestored,t,pageSize=page)
      check(sess.appendTypedTokens(fwRow[0..0],allLogits=true),asJson(unsafeSlice(fwDense,1,0,1)),name & " accurate forward prefill")
      check(sess.appendTypedTokens(fwRow[1..^1],allLogits=true),asJson(unsafeSlice(fwDense,1,1,t)),name & " accurate forward cache")
    # Resume pending gradients with the opt-in policy and compare optimizer
    # state, not just the configuration bit.
    doAssert fwOpt.step(divisor=float64(b*t)).status==typedApplied
    doAssert fwResume.optimizer.step(divisor=float64(b*t)).status==typedApplied
    doAssert forwardModel.typedLanguageCheckpoint(fwOpt)==fwRestored.typedLanguageCheckpoint(fwResume.optimizer)
    var oldForward=parseJson($fwState)
    oldForward["config"].delete("accurateForwardAffine")
    doAssert not restoreTypedLanguageCheckpoint(oldForward,F).model.config.accurateForwardAffine
    var badForward=parseJson($fwState)
    badForward["config"]["accurateForwardAffine"] = %1
    reject:discard restoreTypedLanguageCheckpoint(badForward,F)
    when defined(nimmlOperatorTrace63):
      forwardObs.add(%*{"name":name,"dtype":(when F is float64:"f64" else:"f32"),
        "logits":asJson(fw.logits),"loss":float64(fw.sumLoss),"grads":fwGrads})
    for affinePrecise in [false,true]:
      let nm=build(c,F,products=tgpAccurateResidual,forwardAccurate=affinePrecise,normAccurate=true).model
      let nr=nm.accumulateLanguageLoss(ids,labels)
      doAssert nr.accepted and asJson(nr.logits)==asJson(nm.predict(ids))
      check(nr.logits,r["output"],name & " precise norm logits")
      var ng=newJObject()
      for p in nm.parameters:
        if p.isTrainable:
          check(p.gradientAs(F),r["grads"][p.stableKey],name & " precise norm gradient")
          when defined(nimmlOperatorTrace63):ng[p.stableKey]=asJson(p.gradientAs(F))
      let widened=build(c,F,products=tgpAccurateResidual,forwardAccurate=affinePrecise,
        normAccurate=true,accurateLoss=true).model
      let wide=widened.accumulateLanguageLoss(ids,labels)
      doAssert wide.accepted and asJson(wide.logits)==asJson(nr.logits)
      when F is float64:doAssert wide.sumLoss==nr.sumLoss
      let origParams=nm.parameters
      for index,p in widened.parameters:
        if p.isTrainable:
          let g=p.gradientAs(F)
          let refG=origParams[index].gradientAs(F)
          doAssert equalMem(g.basePtr,refG.basePtr,g.numel*sizeof(F))
      let wo=newTypedOptimizer(typedAdamWConfig(),widened.parameters)
      var wc=widened.typedLanguageCheckpoint(wo)
      doAssert restoreTypedLanguageCheckpoint(wc,F).model.config.accurateLoss
      wc["config"]["accurateLoss"] = %1
      reject:discard restoreTypedLanguageCheckpoint(wc,F)
      wc["config"].delete("accurateLoss")
      doAssert not restoreTypedLanguageCheckpoint(wc,F).model.config.accurateLoss
      let opt=newTypedOptimizer(typedAdamWConfig(),nm.parameters)
      let snapshot=nm.typedLanguageCheckpoint(opt)
      let restored=restoreTypedLanguageCheckpoint(snapshot,F)
      doAssert restored.model.config.accurateForwardNorm
      doAssert asJson(restored.model.predict(ids))==asJson(nr.logits)
      let oneRow=raw[0..<t]
      let dense=restored.model.predict(tokenIds(oneRow))
      let sess=newTypedGenerationSession(restored.model,t,pageSize=2)
      check(sess.appendTypedTokens(oneRow,allLogits=true),asJson(dense),name & " norm prefill")
      doAssert opt.step(divisor=float64(b*t)).status==typedApplied
      doAssert restored.optimizer.step(divisor=float64(b*t)).status==typedApplied
      doAssert nm.typedLanguageCheckpoint(opt)==restored.model.typedLanguageCheckpoint(restored.optimizer)
      var old=parseJson($snapshot)
      old["config"].delete("accurateForwardNorm")
      doAssert not restoreTypedLanguageCheckpoint(old,F).model.config.accurateForwardNorm
      var bad=parseJson($snapshot)
      bad["config"]["accurateForwardNorm"] = %1
      reject:discard restoreTypedLanguageCheckpoint(bad,F)
      when defined(nimmlOperatorTrace63):
        norm64Obs.add(%*{"name":name,"dtype":(when F is float64:"f64" else:"f32"),
          "wideLoss":float64(wide.sumLoss),"affine":affinePrecise,"logits":asJson(nr.logits),"loss":float64(nr.sumLoss),"grads":ng})
    # Lot65: identical full model, gradient and KV decoder results with the
    # historical precise kernel and the new specialized execution path.
    block:
      let normal=build(c,F,products=tgpAccurateResidual,normAccurate=true).model
      let legacy=build(c,F,products=tgpAccurateResidual,normAccurate=true,legacyNorm=true).model
      let a=normal.accumulateLanguageLoss(ids,labels);let z=legacy.accumulateLanguageLoss(ids,labels)
      doAssert a.accepted and z.accepted and asJson(a.logits)==asJson(z.logits) and a.sumLoss==z.sumLoss
      let p=normal.parameters;let q=legacy.parameters
      doAssert p.len==q.len
      for i in 0..<p.len:
        doAssert p[i].stableKey==q[i].stableKey
        if p[i].isTrainable:doAssert asJson(p[i].gradientAs(F))==asJson(q[i].gradientAs(F))
      let sa=newTypedGenerationSession(normal,t,pageSize=2)
      let sz=newTypedGenerationSession(legacy,t,pageSize=2)
      for tok in raw[0..<t]:
        doAssert asJson(sa.appendTypedTokens([tok]))==asJson(sz.appendTypedTokens([tok]))
      let opt=newTypedOptimizer(typedAdamWConfig(),legacy.parameters)
      var ck=legacy.typedLanguageCheckpoint(opt)
      doAssert restoreTypedLanguageCheckpoint(ck,F).model.config.legacyPreciseNormKernel
      ck["config"].delete("legacyPreciseNormKernel")
      doAssert not restoreTypedLanguageCheckpoint(ck,F).model.config.legacyPreciseNormKernel
      ck["config"]["legacyPreciseNormKernel"] = %1
      reject:discard restoreTypedLanguageCheckpoint(ck,F)
    # Lot66: round-trip the opt-in policy and preserve complete-model
    # outputs and gradients; old checkpoints select the existing policy.
    block:
      let normal=build(c,F,products=tgpAccurateResidual,normAccurate=true).model
      let narrow=build(c,F,products=tgpAccurateResidual,normAccurate=true,preferAvx2Norm32=true).model
      let a=normal.accumulateLanguageLoss(ids,labels);let z=narrow.accumulateLanguageLoss(ids,labels)
      doAssert a.accepted and z.accepted and asJson(a.logits)==asJson(z.logits) and a.sumLoss==z.sumLoss
      let p=normal.parameters;let q=narrow.parameters
      doAssert p.len==q.len
      for i in 0..<p.len:
        if p[i].isTrainable:doAssert asJson(p[i].gradientAs(F))==asJson(q[i].gradientAs(F))
      let opt=newTypedOptimizer(typedAdamWConfig(),narrow.parameters)
      var ck=narrow.typedLanguageCheckpoint(opt)
      doAssert restoreTypedLanguageCheckpoint(ck,F).model.config.preferAvx2Norm32
      ck["config"].delete("preferAvx2Norm32")
      doAssert not restoreTypedLanguageCheckpoint(ck,F).model.config.preferAvx2Norm32
      ck["config"]["preferAvx2Norm32"] = %1
      reject:discard restoreTypedLanguageCheckpoint(ck,F)
    # Lot67: extension is independent of the historical/ISA controls.
    block:
      let normal=build(c,F,products=tgpAccurateResidual,normAccurate=true).model
      let extended=build(c,F,products=tgpAccurateResidual,normAccurate=true,extendPreciseNormRows=true).model
      # A longer sequence actually crosses the old eight-row boundary;
      # both models have capacity 16 and use identical repeated fixture ids.
      var tokens,targets:seq[int]
      let sourceTargets=ints(c["labels"])
      for i in 0..<12:
        tokens.add(raw[i mod raw.len])
        targets.add(sourceTargets[i mod sourceTargets.len])
      let longIds=tokenIds([1,12],tokens);let longLabels=tokenIds([1,12],targets)
      let a=normal.accumulateLanguageLoss(longIds,longLabels)
      let z=extended.accumulateLanguageLoss(longIds,longLabels)
      doAssert a.accepted and z.accepted and asJson(a.logits)==asJson(z.logits) and a.sumLoss==z.sumLoss
      let p=normal.parameters;let q=extended.parameters
      doAssert p.len==q.len
      for i in 0..<p.len:
        if p[i].isTrainable:doAssert asJson(p[i].gradientAs(F))==asJson(q[i].gradientAs(F))
      let sn=newTypedGenerationSession(normal,16,pageSize=2)
      let se=newTypedGenerationSession(extended,16,pageSize=2)
      doAssert asJson(sn.appendTypedTokens(tokens))==asJson(se.appendTypedTokens(tokens))
      doAssert asJson(sn.appendTypedTokens([tokens[0]]))==asJson(se.appendTypedTokens([tokens[0]]))
      let opt=newTypedOptimizer(typedAdamWConfig(),extended.parameters)
      var ck=extended.typedLanguageCheckpoint(opt)
      doAssert restoreTypedLanguageCheckpoint(ck,F).model.config.extendPreciseNormRows
      doAssert ck["config"]["forwardGemv"].getInt(-1)==ord(tgvLegacy)
      for policy in TypedGemvPolicy:
        ck["config"]["forwardGemv"] = %ord(policy)
        let restored=restoreTypedLanguageCheckpoint(ck,F)
        doAssert restored.model.config.forwardGemv==policy
        let saved=typedLanguageCheckpoint(restored.model,restored.optimizer)
        doAssert saved["config"]["forwardGemv"].getInt(-1)==ord(policy)
      for bad in [%true, %(-1), %(ord(high(TypedGemvPolicy))+1)]:
        ck["config"]["forwardGemv"]=bad
        reject:discard restoreTypedLanguageCheckpoint(ck,F)
      ck["config"].delete("forwardGemv")
      doAssert restoreTypedLanguageCheckpoint(ck,F).model.config.forwardGemv==tgvLegacy
      ck["config"].delete("extendPreciseNormRows")
      doAssert not restoreTypedLanguageCheckpoint(ck,F).model.config.extendPreciseNormRows
      ck["config"]["extendPreciseNormRows"] = %1
      reject:discard restoreTypedLanguageCheckpoint(ck,F)
    # Exercise selector + tuner checkpoint even in the ordinary CI build.
    let selected=build(c,F,products=tgpAccurateResidual,normAccurate=true,normSite=1,tuning=tbtAnchored).model
    let selectedOut=selected.accumulateLanguageLoss(ids,labels)
    doAssert selectedOut.accepted
    let so=newTypedOptimizer(typedAdamWConfig(),selected.parameters)
    let selectedCheckpoint=selected.typedLanguageCheckpoint(so)
    let resumed=restoreTypedLanguageCheckpoint(selectedCheckpoint,F)
    doAssert resumed.model.config.accurateForwardNormSite==1
    doAssert resumed.model.config.attentionBackwardTuning==tbtAnchored
    doAssert asJson(resumed.model.predict(ids))==asJson(selectedOut.logits)
    var oldTuner=parseJson($selectedCheckpoint)
    oldTuner["config"].delete("attentionBackwardTuning")
    doAssert restoreTypedLanguageCheckpoint(oldTuner,F).model.config.attentionBackwardTuning==tbtAdaptive
    var invalidSite=parseJson($selectedCheckpoint)
    invalidSite["config"]["accurateForwardNormSite"] = %999
    reject:discard restoreTypedLanguageCheckpoint(invalidSite,F)
    var invalidTuner=parseJson($selectedCheckpoint)
    invalidTuner["config"]["attentionBackwardTuning"] = %999
    reject:discard restoreTypedLanguageCheckpoint(invalidTuner,F)
    when defined(nimmlOperatorTrace64):
      # A single occurrence at a time (even if parameter owners are tied).
      # All other arithmetic and gradients remain identical.
      for site in 1..2*c["blocks"].len+1:
        let one=build(c,F,products=tgpAccurateResidual,normAccurate=true,normSite=site).model
        let single=one.accumulateLanguageLoss(ids,labels)
        doAssert single.accepted and asJson(single.logits)==asJson(one.predict(ids))
        var singleGrads=newJObject()
        for p in one.parameters:
          if p.isTrainable:singleGrads[p.stableKey]=asJson(p.gradientAs(F))
        let opt=newTypedOptimizer(typedAdamWConfig(),one.parameters)
        let saved=one.typedLanguageCheckpoint(opt)
        let restored=restoreTypedLanguageCheckpoint(saved,F)
        doAssert restored.model.config.accurateForwardNormSite==site
        doAssert asJson(restored.model.predict(ids))==asJson(single.logits)
        sites64Obs.add(%*{"name":name,"dtype":(when F is float64:"f64" else:"f32"),"site":site,
          "logits":asJson(single.logits),"loss":float64(single.sumLoss),"grads":singleGrads})
      reject:discard build(c,F,normAccurate=true,normSite=2*c["blocks"].len+2)
      reject:discard build(c,F,normAccurate=false,normSite=1)
    obs.add(%*{"name":name,"dtype":(when F is float64:"f64" else:"f32"),
      "output":asJson(pred),"loss":float64(loss.sumLoss),"grads":grads,"nativeGradients":nativeGrads,"accurateGradients":accurateGrads,"affineAccurateGradients":ablations["tgpAffineOnly"],
      "normAccurateGradients":ablations["tgpNormOnly"],
      "normResidualGradients":ablations["tgpNormResidual"],"accurateResidualGradients":ablations["tgpAccurateResidual"],"biasAdjoints":traces})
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

# A real one-token graph large enough to hit both new paths. Odd FFN and
# tied head exercise the scalar tail and the transposed-weight fallback.
proc gemvLanguageParity[F:SomeFloat](_:typedesc[F]) =
  const d=128
  const hidden=2055
  const vocab=131
  let dt=dtypeOf(F)
  let pp=parameterPrecision(dt,dt,dt,dt,dt)
  proc model(policy:TypedGemvPolicy; accurate:bool):TypedLanguageModel[F] =
    var salt=17
    proc param(key:string; dims:openArray[int]; scale=false):TypedParameter =
      inc salt
      let x=emptyOf[F](dims)
      for i in 0..<x.numel:
        x.basePtr[i]=F((i*37+salt*13) mod 113-56)/F(719)+F(ord(scale))
      newTypedParameter(key,x,pp)
    proc norm(name:string):TypedNormSpec =
      typedNorm(param(name&".gamma",[d],true),param(name&".beta",[d]))
    proc proj(name:string; a,b:int):TypedAffineSpec =
      typedAffine(param(name&".w",[a,b]),param(name&".b",[b]))
    let blk=TypedTransformerBlockSpec(norm1:norm("n1"),norm2:norm("n2"),
      q:proj("q",d,d),k:proj("k",d,d div 2),v:proj("v",d,d div 2),
      outProj:proj("o",d,d),ffIn:proj("up",d,hidden),ffOut:proj("down",hidden,d))
    let emb=param("emb",[vocab,d])
    let cfg=typedTransformerConfig(d,4,hidden,kvHeads=2,gradientProducts=tgpAccurateResidual,
      accurateForwardNorm=true,accurateForwardAffine=accurate,forwardGemv=policy)
    newTypedLanguageModel(cfg,16,emb,[blk],norm("final"),typedAffine(emb),F,tieEmbeddings=true)
  proc exact(a,b:TensorOf[F]) =
    doAssert a.shape==b.shape and a.isContiguous and b.isContiguous
    doAssert equalMem(a.basePtr,b.basePtr,a.numel*sizeof(F))
  let ctx=newExecutionContext(threads=4,memoryLimit=128*1024*1024)
  var cells=0
  withContext(ctx):
    for accurate in [false,true]:
      let a=model(tgvLegacy,accurate)
      let b=model(tgvAdaptive,accurate)
      let x=newTypedGenerationSession(a,16,pageSize=2)
      reject:discard newTypedGenerationSession(b,16,prefillThreads= -1)
      reject:discard newTypedGenerationSession(b,16,decodeThreads= -1)
      let y=newTypedGenerationSession(b,16,pageSize=2,prefillThreads=3,decodeThreads=1)
      withThreadBudget(2):
        reject:discard y.appendTypedTokens([vocab])
        doAssert threadBudgetLimit()==2 and y.sessionStats.tokens==0
        reject:discard y.appendTypedTokens([1,vocab])
        doAssert threadBudgetLimit()==2 and y.sessionStats.tokens==0
      exact(x.appendTypedTokens([2,4,6]),y.appendTypedTokens([2,4,6]))
      for tok in [7,11,0,130]:
        let reference=x.appendTypedTokens([tok])
        when defined(nimmlForwardProfile):resetTypedForwardProfile()
        exact(reference,y.appendTypedTokens([tok]))
        when defined(nimmlForwardProfile):
          let phases=lastTypedForwardProfile()
          if phases[pfFfIn].nativeCalls>0:
            doAssert phases[pfFfIn].blockedCells>0 and phases[pfFfIn].tileTasks==1
            doAssert phases[pfQkv].blockedCells==2*d
            doAssert phases[pfQkv].kv64Cells==(if accurate:d else:0)
            doAssert phases[pfHead].blockedCells==0
      doAssert threadBudgetLimit()==0
      doAssert x.sessionTokens==y.sessionTokens
      let ids=tokenIds([1,1],[9])
      let target=tokenIds([1,1],[3])
      let l=a.accumulateLanguageLoss(ids,target)
      let r=b.accumulateLanguageLoss(ids,target)
      doAssert l.accepted and r.accepted and l.sumLoss==r.sumLoss
      exact(l.logits,r.logits)
      let ap=a.parameters;let bp=b.parameters
      doAssert ap.len==bp.len
      for i in 0..<ap.len:
        let g=ap[i].gradientAs(F)
        exact(g,bp[i].gradientAs(F))
        inc cells,g.numel
  ctx.shutdown()
  echo "PASS GEMV tied LM, chunk/decode, one-token logits/loss/gradient bits ",dtypeName(dt)," cells=",cells
gemvLanguageParity(float32)
gemvLanguageParity(float64)

proc productWitness[F:SomeFloat](_:typedesc[F]) =
  let m=33;let n=35;let k=17
  let a=zerosOf[F]([m,k]);let b=zerosOf[F]([k,n])
  let e=F(pow(2.0,(when F is float32: -13.0 else: -27.0)))
  for i in 0..<m:
    a.basePtr[i*k]=F(1)+e
    a.basePtr[i*k+1]=F(-1)
  for j in 0..<n:
    b.basePtr[j]=F(1)-e
    b.basePtr[n+j]=F(1)
  let expected= -e*e
  let old=matmulAs(a,b,F,F,F)
  for i in 0..<old.numel:doAssert old.basePtr[i]==F(0)
  # A second, signed dyadic input with independently representable exact
  # products/sums; includes nonunit feature strides and odd output tails.
  let aa=emptyOf[F]([k,m+1]);let bb=emptyOf[F]([n,k+1])
  for i in 0..<aa.numel:aa.basePtr[i]=F((i*37+11) mod 103-51)/F(64)
  for i in 0..<bb.numel:bb.basePtr[i]=F((i*43+3) mod 113-56)/F(128)
  let av=unsafeTranspose(unsafeSlice(aa,1,1,m+1))
  let bv=unsafeTranspose(unsafeSlice(bb,1,1,k+1))
  var refDyadic:seq[F]
  for i in 0..<m:
    for j in 0..<n:
      var exact=0'i64
      for p in 0..<k:
        exact+=int64(av.basePtr[i*av.strides[0]+p*av.strides[1]]*F(64))*
               int64(bv.basePtr[p*bv.strides[0]+j*bv.strides[1]]*F(128))
      refDyadic.add(F(exact)/F(8192))
  for be in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    for threads in [1,4]:
      let ctx=newExecutionContext(threads=threads,backend=be)
      withContext(ctx):
        let outp=matmulProductAccurate(a,b)
        let st=lastTypedContractionStats()
        doAssert st.nativeCells+st.scalarCells==m*n
        when not defined(nimmlForceScalar):
          if ctx.isa!=isaScalar and (defined(gcc) or defined(clang)):
            doAssert st.nativeCells>0
        for i in 0..<outp.numel:doAssert outp.basePtr[i]==expected
        let xt=matmulProductAccurate(unsafeTranspose(b),unsafeTranspose(a))
        for i in 0..<xt.numel:doAssert xt.basePtr[i]==expected
        let actual=matmulProductAccurate(av,bv)
        for i in 0..<actual.numel:doAssert actual.basePtr[i]==refDyadic[i]
      ctx.shutdown()
  echo "product residual witness ", (when F is float32: "f32" else:"f64"), " = ",expected

productWitness(float32)
productWitness(float64)

proc productParallel[F:SomeFloat](_:typedesc[F]) =
  let m=129;let k=65;let n=129
  let a=emptyOf[F]([m,k]);let b=emptyOf[F]([k,n])
  let step=F(pow(2.0,(when F is float32: -22.0 else: -51.0)))
  for i in 0..<a.numel:a.basePtr[i]=F((i*17+5) mod 31-15)/F(16)+step*F(i mod 3)
  for i in 0..<b.numel:b.basePtr[i]=F((i*23+3) mod 29-14)/F(16)-step*F(i mod 5)
  let ctx1=newExecutionContext(threads=1,backend=backendScalar)
  var refg:TensorOf[F]
  withContext(ctx1):refg=matmulProductAccurate(a,b)
  ctx1.shutdown()
  for be in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let ctx=newExecutionContext(threads=4,backend=be,memoryLimit=8*1024*1024)
    withContext(ctx):
      let g=matmulProductAccurate(a,b)
      let st=lastTypedContractionStats()
      if st.nativeCells>0:doAssert st.tileTasks>1
      for i in 0..<g.numel:doAssert g.basePtr[i]==refg.basePtr[i]
    ctx.shutdown()
  echo "accurate contraction complete-cell parallel parity ", (when F is float64:"f64" else:"f32")
productParallel(float32)
productParallel(float64)

proc realContractTuning[F:SomeFloat](_:typedesc[F]) =
  let m=33;let k=49;let n=53
  let a=emptyOf[F]([m,k]);let b=emptyOf[F]([k,n])
  for i in 0..<a.numel:a.basePtr[i]=F(i mod 19-9)/F(64)
  for i in 0..<b.numel:b.basePtr[i]=F(i mod 23-11)/F(128)
  let scalar=newExecutionContext(threads=1,backend=backendScalar)
  var refs:array[2,TensorOf[F]]
  withContext(scalar):
    refs[0]=matmulAs(a,b,F,F,F)
    refs[1]=matmulProductAccurate(a,b)
  scalar.shutdown()
  let ctx=newExecutionContext(threads=2)
  withContext(ctx):
    var settled:array[2,CpuIsa]
    for i in 0..OrderedTuneCalls+1:
      for p in 0..1:
        let g=if p==0:matmulAs(a,b,F,F,F) else:matmulProductAccurate(a,b)
        let st=lastTypedContractionStats()
        for j in 0..<g.numel:doAssert g.basePtr[j]==refs[p].basePtr[j]
        if ctx.isa==isaAvx512Fma and orderedTuningAllowed():
          doAssert st.tuning.completed==min(i+1,OrderedTuneCalls)
          if i<2:doAssert st.tuning.phase==otpWarmup
          elif i<OrderedTuneCalls:doAssert st.tuning.phase==otpSample
          else:
            doAssert st.tuning.phase==otpSettled
            doAssert st.tuning.avx2Ns>0 and st.tuning.avx512Ns>0
            if i==OrderedTuneCalls:settled[p]=st.isa
            else:doAssert st.isa==settled[p]
        else:doAssert st.tuning.phase==otpBypass
  ctx.shutdown()
  # A failed sample must not consume a calibration slot or leave it busy.
  if resolveBackend(backendAuto)==isaAvx512Fma and orderedTuningAllowed():
    let key:OrderedTuneKey=[99,ord(F is float64),0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    var t=beginOrderedTune(key,isaAvx512Fma,true)
    doAssert t.stats.completed==0
    startOrderedTune(t)
    discard finishOrderedTune(t,false)
    t=beginOrderedTune(key,isaAvx512Fma,true)
    doAssert t.stats.completed==0 and t.stats.phase==otpWarmup
    cancelOrderedTune(t)
    t=beginOrderedTune(key,isaAvx512Fma,true)
    doAssert t.stats.phase==otpAbandoned and t.stats.failures==2 and t.isa==isaAvx512Fma
  echo "Real contraction tuning: independent rounded/accurate policies and failure cleanup PASS"

realContractTuning(float32)
realContractTuning(float64)

when defined(nimmlOperatorTrace):
  if paramCount()>0:writeFile(paramStr(1) & ".operators.json",$operatorObs & "\n")

when defined(nimmlOperatorTrace63):
  if paramCount()>0:writeFile(paramStr(1) & ".forward.json",$forwardObs & "\n")

when defined(nimmlOperatorTrace63):
  if paramCount()>0:writeFile(paramStr(1) & ".norm64.json",$norm64Obs & "\n")

when defined(nimmlOperatorTrace64):
  if paramCount()>0:writeFile(paramStr(1) & ".stages64.json",$stages64Obs & "\n")

when defined(nimmlOperatorTrace64):
  if paramCount()>0:writeFile(paramStr(1) & ".sites64.json",$sites64Obs & "\n")
