## Paired old scalar/ordered ISA attention on the same cache and context.
## Warmed modes alternate per repetition. Full geometry grid plus isolated
## score/value phase ablations and explicit hardware-backed ISA comparisons.
## Timed regions exclude compilation, setup and validation.
{.define: nimmlGemvComparison.}
import std/[sequtils,monotimes,times,math,os,strutils]
import nimml/core/[tensor,dtype,token_ids,alloc]
import nimml/parallel/pool
import nimml/nn/typed_transformer
import nimml/optim/typed_optimizer
import nimml/ops/[typed_attention,typed_reduce,typed_normalization]
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/backend/precision/[ordered_attention,ordered_contract]

proc patterned[F:SomeFloat](dims:openArray[int];seed:int;_:typedesc[F]):TensorOf[F] =
  result=emptyOf[F](dims)
  for i in 0..<result.numel:result.basePtr[i]=F((i*17+seed*13) mod 97-48)/F(512)

proc elapsed(start:MonoTime):float64 = float64((getMonoTime()-start).inNanoseconds)/1e6

proc assertSame[F:SomeFloat](x,y:TensorOf[F]) =
  doAssert x.shape==y.shape
  for i in 0..<x.numel:
    when defined(arm64) or defined(aarch64):
      let a=float64(x.basePtr[i]);let b=float64(y.basePtr[i])
      let tol=(when F is float64:2e-13 else:4e-6)
      doAssert abs(a-b)<=tol*max(1.0,abs(b))
    elif F is float64:doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i])
    else:doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i])

proc exactNormBits[F:SomeFloat](x,y:TensorOf[F]) =
  doAssert x.shape==y.shape
  for i in 0..<x.numel:
    when F is float64:doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i])
    else:doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i])

proc pair[F:SomeFloat](width,groups,n,threads:int;backend:BackendKind;
    phase:string; policies:openArray[TypedAttentionKernel];_:typedesc[F]) =
  let q=patterned([1,4,1,width],3,F)
  let k=patterned([1,groups,n,width],1,F)
  let v=patterned([1,groups,n,width],2,F)
  let cache=newTypedKvCache(1,groups,width,width,n,F,pageSize=64)
  cache.appendKv(k,v)
  let ctx=newExecutionContext(threads=threads,backend=backend,memoryLimit=256*1024*1024)
  withContext(ctx):
    let scalar=typedAttentionConfig(causal=true,queryStart=n-1,kernel=takScalar)
    let expected=typedAttentionCached(q,cache,scalar)
    let iters=if n>=2048:4 else:8
    for p in policies:
      let cfg=typedAttentionConfig(causal=true,queryStart=n-1,kernel=p)
      assertSame(typedAttentionCached(q,cache,cfg),expected)
      for i in 0..<iters:discard typedAttentionCached(q,cache,cfg)
    for rep in 0..<5:
      for j in 0..<policies.len:
        let idx=if rep mod 2==0:j else:policies.high-j
        let p=policies[idx]
        let cfg=typedAttentionConfig(causal=true,queryStart=n-1,kernel=p)
        let start=getMonoTime()
        for i in 0..<iters:discard typedAttentionCached(q,cache,cfg)
        let ms=elapsed(start)/float64(iters)
        let st=lastTypedAttentionStats()
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==4*n and st.scoreReplayKeys==0
        if p==takScalar: doAssert st.isa==isaScalar
        echo phase,",",(when F is float64:"f64" else:"f32"),",",threads,",",n,",",
          width,",4,",groups,",",backend,",",p,",",st.isa,",",rep,",",ms,",",
          st.scoreVectorKeys,",",st.scoreScalarKeys,",",st.scoreReplayKeys,",",
          st.valueVectorTiles,",",st.valueScalarTiles,",",st.workerChunks,",",st.estimatedWork,",",cache.kvStats.allocatedBytes,",",ctx.memoryPeakUsed
    doAssert cache.kvStats.tokens==n
  ctx.shutdown()

proc bench[F:SomeFloat](_:typedesc[F]) =
  for threads in [1,2,4,8]:
    for geom in [(64,1),(64,2),(64,4),(128,2)]:
      for n in [128,512,2048,8192]:
        pair(geom[0],geom[1],n,threads,backendAuto,"paired",[takScalar,takAuto],F)
  # Independently disable the two optimizations. This gives end-to-end
  # ablations, not additive phase timing estimates.
  for threads in [1,4]:
    for width in [64,128]:
      pair(width,2,8192,threads,backendAuto,"ablation",
        [takScalar,takAuto,takScoreOnly,takValuesOnly],F)
  for backend in [backendAvx2,backendAvx512,backendNeon]:
    let want=case backend
      of backendAvx2:isaAvx2Fma
      of backendAvx512:isaAvx512Fma
      of backendNeon:isaNeon
      else:isaScalar
    if resolveBackend(backend)!=want:continue
    for threads in [1,4]:
      for width in [64,128]:
        pair(width,2,8192,threads,backend,"isa",[takScalar,takAuto],F)

proc backwardPair[F:SomeFloat](width,groups,n,threads:int;backend:BackendKind;
    phase:string;_:typedesc[F]) =
  let q=patterned([1,4,n,width],3,F)
  let k=patterned([1,groups,n,width],1,F)
  let v=patterned([1,groups,n,width],2,F)
  let dy=patterned([1,4,n,width],4,F)
  let ctx=newExecutionContext(threads=threads,backend=backend,memoryLimit=256*1024*1024)
  withContext(ctx):
    const modes=[(takScalar,tgaNative),(takAuto,tgaNative),
                 (takScalar,tgaCompensated),(takAuto,tgaCompensated)]
    var caches:array[4,TypedAttentionCache[F]]
    var refs:array[2,TypedAttentionGradients[F]]
    for i,mode in modes:
      let cfg=typedAttentionConfig(causal=true,kernel=mode[0],gradientAccumulation=mode[1])
      caches[i]=typedAttentionForward(q,k,v,cfg).cache
      let g=typedAttentionBackward(caches[i],dy)
      if i mod 2==0:refs[i div 2]=g
      else:
        let refg=refs[i div 2]
        assertSame(g.dq,refg.dq);assertSame(g.dk,refg.dk);assertSame(g.dv,refg.dv)
    let iters=if n<=32:3 else:1
    for rep in 0..<5:
      for j in 0..<modes.len:
        let i=if rep mod 2==0:j else:modes.high-j
        let mode=modes[i]
        let start=getMonoTime()
        for t in 0..<iters:discard typedAttentionBackward(caches[i],dy)
        let ms=elapsed(start)/float64(iters)
        let st=lastTypedAttentionBackwardStats()
        let visible=4*n*(n+1) div 2
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
        doAssert st.dpVectorKeys+st.dpScalarKeys==visible
        doAssert st.scoreReplayKeys==0 and st.dpReplayKeys==0
        if mode[0]==takScalar:doAssert st.isa==isaScalar
        echo phase,",",(when F is float64:"f64" else:"f32"),",",threads,",",n,",",
          width,",4,",groups,",",backend,",",mode[0],",",mode[1],",",st.isa,",",rep,",",ms,",",
          st.scoreVectorKeys,",",st.scoreScalarKeys,",",st.scoreReplayKeys,",",
          st.dpVectorKeys,",",st.dpScalarKeys,",",st.dpReplayKeys,",",
          st.updateVectorTiles,",",st.updateScalarTiles,",",st.workerChunks,",",
          st.correctionBytes,",",st.deltaBytes
  ctx.shutdown()

proc backwardBench[F:SomeFloat](_:typedesc[F]) =
  for threads in [1,4]:
    for geom in [(64,1),(64,2),(64,4),(128,2)]:
      for n in [32,128,256]:
        backwardPair(geom[0],geom[1],n,threads,backendAuto,"backward",F)
  for backend in [backendAvx2,backendAvx512,backendNeon]:
    let want=case backend
      of backendAvx2:isaAvx2Fma
      of backendAvx512:isaAvx512Fma
      of backendNeon:isaNeon
      else:isaScalar
    if resolveBackend(backend)!=want:continue
    for width in [64,128]:
      backwardPair(width,2,128,1,backend,"backward_isa",F)

proc pairedBackends():seq[BackendKind] =
  result = @[backendAuto]
  if resolveBackend(backendAvx2)==isaAvx2Fma:result.add(backendAvx2)
  if resolveBackend(backendAvx512)==isaAvx512Fma:result.add(backendAvx512)
  if resolveBackend(backendNeon)==isaNeon:result.add(backendNeon)

proc tuningSamples(st:OrderedTuneStats):string =
  for ns in st.avx2SamplesNs:result.add("," & $ns)
  for ns in st.avx512SamplesNs:result.add("," & $ns)

proc lot56Bench[F:SomeFloat](_:typedesc[F]) =
  const dtype=(when F is float64:"f64" else:"f32")
  let backends=pairedBackends()
  for threads in [1,2,4,8]:
    var contexts:seq[ExecutionContext]
    for be in backends:contexts.add(newExecutionContext(threads=threads,backend=be,memoryLimit=128*1024*1024))
    # Interleave actual backends, not only scalar/SIMD policies within one
    # backend. The captured forward and inputs are shared by every run.
    for width in [64,128]:
      for groups in [1,2,4]:
        let n=128
        let q=patterned([1,4,n,width],3,F);let k=patterned([1,groups,n,width],1,F)
        let v=patterned([1,groups,n,width],2,F);let dy=patterned([1,4,n,width],4,F)
        let cache=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,backwardSchedule=tbsGroups)).cache
        var refg:TypedAttentionGradients[F]
        for i,ctx in contexts:
          withContext(ctx):
            let g=typedAttentionBackward(cache,dy)
            if i==0:refg=g
            else:
              assertSame(g.dq,refg.dq);assertSame(g.dk,refg.dk);assertSame(g.dv,refg.dv)
        # Eight successful real calls per auto key before the settled
        # measurement. Alternate explicit competitors during warmup too.
        for warm in 1..<OrderedTuneCalls:
          for j in 0..<contexts.len:
            let i=if warm mod 2==0:j else:contexts.high-j
            withContext(contexts[i]):
              discard typedAttentionBackward(cache,dy)
        for rep in 0..<5:
          for j in 0..<contexts.len:
            let i=if rep mod 2==0:j else:contexts.high-j
            let ctx=contexts[i]
            withContext(ctx):
              let start=getMonoTime()
              discard typedAttentionBackward(cache,dy)
              let ms=elapsed(start);let st=lastTypedAttentionBackwardStats()
              echo "attention,",dtype,",",threads,",",n,",",width,",",width,",",groups,",",
                backends[i],",compensated,",st.isa,",",rep,",",ms,",",st.scoreVectorKeys,",",
                st.scoreScalarKeys,",",st.workerChunks,",",st.correctionBytes+st.deltaBytes,",",
                st.tuning.phase,",",st.tuning.completed,",",st.tuning.avx2Ns,",",st.tuning.avx512Ns,tuningSamples(st.tuning)
    for (m,k,n) in [(33,65,129),(128,128,128),(128,256,256)]:
      let a=patterned([m,k],3,F);let b=patterned([k,n],4,F)
      var refs:array[2,TensorOf[F]]
      # Same inputs, warm both policies and verify actual ISA results.
      for i,ctx in contexts:
        withContext(ctx):
          for p in 0..1:
            let g=if p==0:matmulAs(a,b,F,F,F) else:matmulProductAccurate(a,b)
            if i==0:refs[p]=g
            else:assertSame(g,refs[p])
      for warm in 1..<OrderedTuneCalls:
        for j in 0..<contexts.len*2:
          let idx=if warm mod 2==0:j else:contexts.len*2-1-j
          let i=idx div 2;let p=idx mod 2
          withContext(contexts[i]):
            if p==0:discard matmulAs(a,b,F,F,F)
            else:discard matmulProductAccurate(a,b)
      for rep in 0..<5:
        for j in 0..<contexts.len*2:
          let idx=if rep mod 2==0:j else:contexts.len*2-1-j
          let i=idx div 2;let p=idx mod 2
          withContext(contexts[i]):
            let start=getMonoTime()
            if p==0:discard matmulAs(a,b,F,F,F)
            else:discard matmulProductAccurate(a,b)
            let ms=elapsed(start);let st=lastTypedContractionStats()
            doAssert st.nativeCells+st.scalarCells==m*n
            echo "contraction,",dtype,",",threads,",",m,",",k,",",n,",0,",
              backends[i],",",(if p==0:"rounded" else:"accurate"),",",st.isa,",",rep,",",ms,",",
              st.nativeCells,",",st.scalarCells,",",st.tileTasks,",0,",
              st.tuning.phase,",",st.tuning.completed,",",st.tuning.avx2Ns,",",st.tuning.avx512Ns,tuningSamples(st.tuning)
    for ctx in contexts:ctx.shutdown()

const arms69=[tgvLegacy,tgvAdaptive,tgvBlocked,tgvParallel,tgvAdaptive,tgvAdaptive]
const order69=[0,1,5,2,4,3]

proc budgets69(seed:int):seq[int] =
  if seed mod 4<2: @[1,2,4,8] else: @[8,4,2,1]

proc label69(arm:int):string =
  if arm==1:"adaptive68" else: $arms69[arm]

when defined(nimmlLot70Bench):
  const micro70 = [(7,64),(8,7),(8,8),(9,9),(16,15),(16,16),(31,17),(32,32),
    (63,31),(64,32),(64,63),(64,64),(96,63),(127,64),(128,63),(128,64),
    (128,65),(129,64),(63,129),(15,257),(127,129),(128,128)]
  const tasks70 = [(512,256),(512,512),(512,768),(768,512),(768,768),
    (1024,1024),(2048,2048)]

  proc benchMicro70[F:SomeFloat](seed,budget:int;_:typedesc[F]) =
    const dtype=when F is float64:"f64" else:"f32"
    var backends=pairedBackends()
    if backends.len>1:backends.delete(0)
    for be in backends:
      let ctx=newExecutionContext(threads=budget,backend=be)
      withContext(ctx):
        let shapes=if budget==1: @micro70 else: @tasks70
        for (k,n) in shapes:
          let x=patterned([1,k],seed,F)
          let w=patterned([k,n],seed+3,F)
          for accurate in [false,true]:
            template compute(policy:TypedGemvPolicy):untyped =
              (if accurate:matmulProductAccurate(x,w,policy)
               else:matmulAs(x,w,F,F,F,policy))
            let refY=compute(tgvLegacy)
            var traces:array[2,string]
            # One warm call per candidate then 3 or 6 balanced rounds.
            # Persist every timed candidate for an independent vote replay.
            if budget>1 and k*n>131072:
              for i in 0..<28:
                for arm in 0..1:
                  gemvExperiment=if arm==0:geLot69 else:geStable
                  let y=compute(tgvAdaptive)
                  exactNormBits(y,refY)
                  let st=lastTypedContractionStats()
                  if st.scheduling.phase in {otpWarmup,otpSample}:
                    if traces[arm].len>0:traces[arm].add("|")
                    traces[arm].add($st.tileTasks & "/" & $st.scheduling.elapsedNs)
            let iters=if budget==1:min(128,max(1,32768 div (k*n))) else:1
            for rep in -2..<8:
              for pos in 0..1:
                let arm=(pos+seed+rep+2) mod 2
                gemvExperiment=if arm==0:geLot69 else:geStable
                var y:TensorOf[F]
                resetTensorAllocationCount()
                let start=getMonoTime()
                for it in 0..<iters:y=compute(tgvAdaptive)
                let ns=(getMonoTime()-start).inNanoseconds
                let st=lastTypedContractionStats()
                doAssert tensorAllocationCount()==iters
                doAssert st.replayedCells==0 and st.nativeCells+st.scalarCells==n
                doAssert st.scheduling.phase in {otpBypass,otpSettled}
                exactNormBits(y,refY)
                if rep>=0:
                  echo seed,",",dtype,",",budget,",",be,",",k,",",n,",",ord(accurate),",",arm,
                    ",",rep,",",pos,",",iters,",",ns,",",st.isa,",",st.nativeCells,",",
                    st.scalarCells,",",st.smallCells,",",st.kv64Cells,",",st.tileTasks,",",
                    st.scheduling.phase,",",st.scheduling.limit,",",st.scheduling.completed,",",
                    (if rep==0:traces[arm] else:"")
      ctx.shutdown()

  proc benchSessions70[F:SomeFloat](model:TypedLanguageModel[F];seed,d:int;
      accurate:bool;input:seq[int]) =
    # One fresh process per (backend, dtype, budgets, width, prefix, start).
    # All arms reuse immutable weights and each repetition has its own KV.
    const dtype=when F is float64:"f64" else:"f32"
    let pre=parseInt(paramStr(6))
    let dec=parseInt(paramStr(7))
    let prefix=parseInt(paramStr(8))
    let tokens=parseInt(paramStr(9))
    let be=parseEnum[BackendKind](paramStr(10))
    let restart=parseInt(paramStr(11))
    let focus=tokens==24
    let arms=if focus: @[geLot69,geStable,geLocalFixed,geSplitFixed,geSplitTuned,geStable]
             else: @[geLot69,geStable]
    doAssert be in pairedBackends() and tokens in [24,96] and prefix in [8,32]
    doAssert not focus or (d==512 and pre==2 and dec==2)
    doAssert pre in [1,2,4,8] and dec in [1,2,4,8]
    let ctx=newExecutionContext(threads=max(pre,dec),backend=be,memoryLimit=128*1024*1024)
    var refPrefill:TensorOf[F]
    var refLogits:array[96,TensorOf[F]]
    withContext(ctx):
      for rep in 0..(if focus:6 else:4):
        for pos in 0..<arms.len:
          let base=if focus:order69[pos] else:pos
          # Each primary arm starts with an empty tuner for this workload.
          # Fixed and split controls reuse the corresponding warmed keys.
          let arm=if rep!=0:(base+rep+restart+seed) mod arms.len
                  elif pos<2:(pos+restart+seed div 2) mod 2
                  else:pos
          if rep==0 and arm==5:continue
          gemvExperiment=arms[arm]
          let sess=newTypedGenerationSession(model,input.len,pageSize=8,
            prefillThreads=pre,decodeThreads=dec)
          var logits:array[96,TensorOf[F]]
          var times:array[3,int64]
          var ends:array[3,array[13,GemvDecision]]
          resetTensorAllocationCount()
          let begin=getMonoTime()
          let pf=sess.appendTypedTokens(input[0..<prefix])
          let pfNs=(getMonoTime()-begin).inNanoseconds
          let pfAlloc=tensorAllocationCount()
          resetTensorAllocationCount()
          var first=0
          for phase,stop in [1,20,tokens]:
            let start=getMonoTime()
            for i in first..<stop:
              gemvDecisionCount=0
              logits[i]=sess.appendTypedTokens([input[prefix+i]])
            times[phase]=(getMonoTime()-start).inNanoseconds
            doAssert gemvDecisionCount==13
            ends[phase]=gemvDecisions
            first=stop
          let allocations=tensorAllocationCount()
          doAssert sess.sessionStats.tokens==prefix+tokens
          if refPrefill==nil:
            refPrefill=pf
            refLogits=logits
          else:
            exactNormBits(pf,refPrefill)
            for i in 0..<tokens:exactNormBits(logits[i],refLogits[i])
          # Materialize receipts outside timed regions, not in another process.
          var decisions:array[3,string]
          for phase in 0..2:
            for j,item in ends[phase]:
              if j>0:decisions[phase].add("|")
              decisions[phase].add($ord(item.isa) & "/" & $item.tasks & "/" &
                $ord(item.isaPhase) & "/" & $ord(item.phase) & "/" & $item.steps)
              doAssert item.tasks<=dec
              if phase>0:doAssert item.phase in {otpBypass,otpSettled} and
                item.isaPhase in {otpBypass,otpSettled}
          echo seed,",",dtype,",",d,",",ord(accurate),",",pre,",",dec,",",prefix,",",tokens,
            ",",be,",",restart,",",rep,",",pos,",",arm,",",gemvExperiment,",",pfNs,",",
            times[0],",",times[1],",",times[2],",",pfAlloc,",",allocations,",",
            decisions[0],",",decisions[1],",",decisions[2]
    ctx.shutdown()
    gemvExperiment=geStable

when defined(nimmlLot71Bench):
  include lot71/projections
  when defined(nimmlLot72Bench):
    include lot72/decode
    when defined(nimmlLot73Bench):
      include lot73/decode

proc benchLanguage[F:SomeFloat](_:typedesc[F];forwardPrototype=false;normPrototype=false;
    decodeSmall=false;decodeWidth=256;decodeSeed=17;compareNormIsa=false;compareNormRows=false;
    compareGemv=false;gemvAccurate=false;lot69=false) =
  # Larger than the Decimal fixtures; performance only, no claim of
  # high-precision reference on this synthetic model.
  let d=if decodeSmall:decodeWidth else:256
  let hidden=d*3 div 2;const vocab=128
  let n=if defined(nimmlLot70Bench) or defined(nimmlLot71Bench):128 elif not decodeSmall:32 elif compareNormRows:132 elif compareNormIsa and d<=128:136 else:64
  const dtype=(when F is float64:"f64" else:"f32")
  const policies=[tgpRounded,tgpAffineOnly,tgpNormOnly,tgpAccurate,tgpNormResidual,tgpAccurateResidual]
  proc build(policy:TypedGradientProducts;accurateForward=false;accurateNorm=false;legacyNorm=false;preferNarrow=false;extendRows=false;gemv=tgvLegacy):TypedLanguageModel[F] =
    let dt=dtypeOf(F);let pp=parameterPrecision(dt,dt,dt,dt,dt)
    var salt=if decodeSmall:decodeSeed else:0
    proc param(key:string;shape:openArray[int];gamma=false):TypedParameter =
      inc salt
      let x=patterned(shape,salt,F)
      if gamma:
        for i in 0..<x.numel:x.basePtr[i]+=F(1)
      newTypedParameter(key,x,pp)
    proc aff(key:string;ni,no:int):TypedAffineSpec =
      typedAffine(param(key&".w",[ni,no]),param(key&".b",[no]))
    proc norm(key:string):TypedNormSpec =
      typedNorm(param(key&".gamma",[d],true),param(key&".beta",[d]))
    var blocks:seq[TypedTransformerBlockSpec]
    for i in 0..<2:
      let p="b" & $i
      blocks.add(TypedTransformerBlockSpec(norm1:norm(p&".n1"),norm2:norm(p&".n2"),
        q:aff(p&".q",d,d),k:aff(p&".k",d,d div 2),v:aff(p&".v",d,d div 2),
        outProj:aff(p&".o",d,d),ffIn:aff(p&".up",d,hidden),ffOut:aff(p&".down",hidden,d)))
    let emb=param("emb",[vocab,d])
    newTypedLanguageModel(typedTransformerConfig(d,4,hidden,kvHeads=2,gradientProducts=policy,accurateForwardAffine=accurateForward,accurateForwardNorm=accurateNorm,legacyPreciseNormKernel=legacyNorm,preferAvx2Norm32=preferNarrow,extendPreciseNormRows=extendRows,forwardGemv=gemv),
      n,emb,blocks,norm("final"),typedAffine(emb,param("head.b",[vocab])),F,tieEmbeddings=true)
  var input,target:seq[int]
  for i in 0..<n:input.add((i*17+3) mod vocab);target.add((i*13+1) mod vocab)
  let ids=tokenIds([1,n],input);let labels=tokenIds([1,n],target)
  when defined(nimmlLot73Bench):
    if paramStr(1)=="--lot73-model":
      let model=build(tgpAccurateResidual,accurateForward=gemvAccurate,
        accurateNorm=true,gemv=tgvAdaptive)
      model73(model,decodeSeed,d,input)
      return
  when defined(nimmlLot72Bench):
    if paramStr(1)=="--lot72-model":
      let m72=build(tgpAccurateResidual,accurateForward=gemvAccurate,
        accurateNorm=true,gemv=tgvAdaptive)
      model72(m72,decodeSeed,d,input)
      return
  when defined(nimmlLot71Bench):
    if paramStr(1)=="--lot71-session":
      let m71=build(tgpAccurateResidual,accurateForward=gemvAccurate,
        accurateNorm=true,gemv=tgvAdaptive)
      benchSessions71(m71,decodeSeed,d,input)
      return
  when defined(nimmlLot70Bench):
    if paramStr(1)=="--lot70-session":
      let model=build(tgpAccurateResidual,accurateForward=gemvAccurate,
        accurateNorm=true,gemv=tgvAdaptive)
      benchSessions70(model,decodeSeed,d,gemvAccurate,input)
      return
  if compareNormRows or compareGemv:
    # Exact lot66 row admission versus extended SIMD, same default ISA,
    # weights and cache. Uninstrumented timings and phase attribution use
    # separate binaries. The prefill and decode arms share the same session.
    # Lot68 varies only the one-row policy. Reuse sessions, timing and
    # bit checks; isolate each width/product pair in a fresh tuner process.
    var models= @[build(tgpAccurateResidual,accurateForward=gemvAccurate,accurateNorm=true),
                build(tgpAccurateResidual,accurateForward=gemvAccurate,accurateNorm=true,
                  extendRows=compareNormRows,gemv=(if compareGemv:tgvAdaptive else:tgvLegacy))]
    if lot69:
      # Four distinct sets of model weights. Both adaptive implementations
      # and the duplicate arm share the same immutable model.
      for policy in [tgvBlocked,tgvParallel]:
        models.add(build(tgpAccurateResidual,accurateForward=gemvAccurate,
          accurateNorm=true,gemv=policy))
    let repetitions=if lot69:6 elif defined(nimmlForwardProfile):4 elif compareGemv:8 else:12
    let budgets=if lot69:budgets69(decodeSeed) elif compareGemv: @[1,2,4,8] else: @[1,4,8]
    let prefixes=if compareGemv: @[8,32] else: @[8,9,32,128]
    for threads in budgets:
      let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
      withContext(ctx):
        for prefix in prefixes:
          var referencePrefill:TensorOf[F]
          var reference:seq[TensorOf[F]]
          let revisit=lot69 and not defined(nimmlForwardProfile) and
            F is float32 and d==512 and threads==2 and prefix==8 and gemvAccurate
          let rounds=if revisit:24 else:repetitions
          let warm=if lot69:3 else:2
          for rep in -warm..<rounds:
            for j in 0..<(if lot69:6 else:4):
              let arm=if lot69:(order69[j]+rep+6+decodeSeed) mod 6
                      else:(j+rep+2+decodeSeed) mod 4
              benchmarkLot68=compareGemv and (not lot69 or arm==1)
              let model=if lot69:[0,1,2,3,1,1][arm] else:arm div 2
              let sess=newTypedGenerationSession(models[model],n,pageSize=8)
              when defined(nimmlForwardProfile):
                resetTypedForwardProfile()
              if compareGemv:resetTensorAllocationCount()
              let preStart=getMonoTime()
              let prefill=sess.appendTypedTokens(input[0..<prefix])
              let preNs=(getMonoTime()-preStart).inNanoseconds
              let preAllocs=if compareGemv:tensorAllocationCount() else:0
              if compareGemv:resetTensorAllocationCount()
              when defined(nimmlForwardProfile):
                let preProfile=lastTypedForwardProfile()
                resetTypedForwardProfile()
              var logits:array[4,TensorOf[F]]
              let decStart=getMonoTime()
              for i in 0..<4:logits[i]=sess.appendTypedTokens([input[prefix+i]])
              let decNs=(getMonoTime()-decStart).inNanoseconds
              let decAllocs=if compareGemv:tensorAllocationCount() else:0
              when defined(nimmlForwardProfile):
                let decProfile=lastTypedForwardProfile()
              if referencePrefill==nil:
                referencePrefill=prefill
                reference= @logits
              else:
                exactNormBits(prefill,referencePrefill)
                for i in 0..<4:exactNormBits(logits[i],reference[i])
              doAssert sess.sessionStats.tokens==prefix+4
              if rep>=0:
                var common=dtype & "," & $decodeSeed & "," & $threads & "," & $d & "," &
                  $prefix & "," & $arm & "," & $rep & ","
                if lot69:common.add(label69(arm) & "," & $j & ",")
                let preCommon=if compareGemv: common & $ord(gemvAccurate) & "," & $preAllocs & "," else:common
                let decCommon=if compareGemv: common & $ord(gemvAccurate) & "," & $decAllocs & "," else:common
                when defined(nimmlForwardProfile):
                  for mode in ["prefill","decode"]:
                    let samples=if mode=="prefill":preProfile else:decProfile
                    let total=if mode=="prefill":preNs else:decNs
                    var line=mode & "," & (if mode=="prefill":preCommon else:decCommon) & $total & "," & $ctx.memoryPeakUsed
                    for phase in TypedForwardPhase:
                      line.add("," & $samples[phase].calls & "," & $samples[phase].nanoseconds)
                    for phase in TypedForwardPhase:
                      if phase in TypedForwardAffinePhases:
                        let item=samples[phase]
                        line.add("," & $item.nativeCalls & "," & $item.nativeCells & "," &
                          $item.scalarCells & "," & $item.replayedCells & "," & $item.tileTasks)
                        if compareGemv:line.add("," & $item.blockedCells)
                        if lot69:line.add("," & $item.kv64Cells & "," & $item.tuningCalls & "," & $item.settledCalls)
                        for isa in CpuIsa:line.add("," & $item.isaCalls[isa])
                    echo line
                else:
                  echo "prefill,",preCommon,float64(preNs)/1e6,",",ctx.memoryPeakUsed
                  echo "decode,",decCommon,float64(decNs)/4e6,",",ctx.memoryPeakUsed
      ctx.shutdown()
    return
  if decodeSmall:
    let models=[build(tgpAccurateResidual,accurateNorm=true,legacyNorm=not compareNormIsa),
                build(tgpAccurateResidual,accurateNorm=true,preferNarrow=compareNormIsa)]
    for threads in [1,4,8]:
      let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
      withContext(ctx):
        let prefixes=if compareNormIsa and d<=128: @[8,32,128] else: @[8,32]
        for prefix in prefixes:
          var reference:seq[TensorOf[F]]
          for rep in -2..<12:
            for j in 0..<4:
              let arm=(j+(rep+2)+decodeSeed) mod 4
              let sess=newTypedGenerationSession(models[arm div 2],n,pageSize=8)
              discard sess.appendTypedTokens(input[0..<prefix])
              var logits:array[4,TensorOf[F]]
              let start=getMonoTime()
              for i in 0..<4:logits[i]=sess.appendTypedTokens([input[prefix+i]])
              let ms=elapsed(start)/4.0
              if reference.len==0:reference= @logits
              else:
                for i in 0..<4:exactNormBits(logits[i],reference[i])
              doAssert sess.sessionStats.tokens==prefix+4
              if rep>=0:echo dtype,",",decodeSeed,",",threads,",",d,",",prefix,",",arm,",",rep,",",ms,",",ctx.memoryPeakUsed
      ctx.shutdown()
    return
  if forwardPrototype or normPrototype:
    var models = @[build(tgpAccurateResidual),build(tgpAccurateResidual,true)]
    if normPrototype:
      models.add(build(tgpAccurateResidual,accurateNorm=true))
      models.add(build(tgpAccurateResidual,true,true))
    let reference=models.mapIt(it.predict(ids))
    for i in 1..<reference.len:
      for j in 0..<reference[0].numel:
        let a=reference[0].basePtr[j];let b=reference[i].basePtr[j]
        doAssert abs(a-b)<=F((when F is float64:2e-10 else:8e-5))*max(F(1),abs(a))
    for threads in [1,4,8]:
      let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
      withContext(ctx):
        for mode in ["predict","train"]:
          for rep in -4..<12:
            for j in 0..<models.len:
              let i=if rep mod 2==0:j else:models.high-j
              let m=models[i]
              for p in m.parameters:p.zeroGrad()
              var logits:TensorOf[F];var loss=F(0)
              let start=getMonoTime()
              if mode=="predict":logits=m.predict(ids)
              else:
                let batch=m.accumulateLanguageLoss(ids,labels)
                doAssert batch.accepted and batch.tokens==n
                logits=batch.logits;loss=batch.sumLoss
              let ms=elapsed(start)
              assertSame(logits,reference[i])
              if rep>=0:
                echo dtype,",",threads,",",d,",",hidden,",",n,",2,4,2,",vocab,",",mode,",",i,",",rep,",",ms,",",loss,",",ctx.memoryPeakUsed
              for p in m.parameters:p.zeroGrad()
      ctx.shutdown()
    return
  var models:seq[TypedLanguageModel[F]]
  for policy in policies:models.add(build(policy))
  let expected=models[0].predict(ids)
  for threads in [1,4]:
    var contexts:seq[ExecutionContext]
    for _ in policies:contexts.add(newExecutionContext(threads=threads,memoryLimit=128*1024*1024))
    for rep in -2..<3:
      for j in 0..<policies.len:
        let i=if rep mod 2==0:j else:policies.high-j
        let m=models[i]
        let ctx=contexts[i]
        withContext(ctx):
          for p in m.parameters:p.zeroGrad()
          let start=getMonoTime()
          let batch=m.accumulateLanguageLoss(ids,labels)
          let ms=elapsed(start)
          doAssert batch.accepted and batch.tokens==n
          assertSame(batch.logits,expected)
          if rep>=0:
            echo dtype,",",threads,",",d,",",hidden,",",n,",2,4,2,",vocab,",",policies[i],",",rep,",",ms,",",
              batch.sumLoss,",",ctx.memoryPeakUsed
          for p in m.parameters:p.zeroGrad()
    for ctx in contexts:ctx.shutdown()

proc lot58Pair[F:SomeFloat](width,n,groups,threads:int;backend:BackendKind;
    mode:TypedGradientAccumulation;_:typedesc[F]) =
  const dtype=(when F is float64:"f64" else:"f32")
  let q=patterned([1,4,n,width],3,F);let k=patterned([1,groups,n,width],1,F)
  let v=patterned([1,groups,n,width],2,F);let dy=patterned([1,4,n,width],4,F)
  let ctx=newExecutionContext(threads=threads,backend=backend,memoryLimit=128*1024*1024)
  withContext(ctx):
    const schedules=[tbsGroups,tbsSplit,tbsAuto]
    var caches:array[3,TypedAttentionCache[F]]
    var expected:TypedAttentionGradients[F]
    for i,sc in schedules:
      caches[i]=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
        gradientAccumulation=mode,backwardSchedule=sc,backwardLayout=tblRows)).cache
      let g=typedAttentionBackward(caches[i],dy)
      if i==0:expected=g
      else:
        assertSame(g.dq,expected.dq);assertSame(g.dk,expected.dk);assertSame(g.dv,expected.dv)
    # Auto ISA selection uses real calls with schedule-specific keys. The
    # diagnostic explicit schedules are interleaved, including warmup.
    let warmups=if backend==backendAuto:2*OrderedTuneCalls else:OrderedTuneCalls
    for warm in 1..<warmups:
      for j in 0..<schedules.len:
        let i=if warm mod 2==0:j else:schedules.high-j
        discard typedAttentionBackward(caches[i],dy)
    for rep in 0..<5:
      for j in 0..<schedules.len:
        let i=if rep mod 2==0:j else:schedules.high-j
        let start=getMonoTime()
        let grad=typedAttentionBackward(caches[i],dy)
        let ms=elapsed(start);let st=lastTypedAttentionBackwardStats()
        assertSame(grad.dq,expected.dq);assertSame(grad.dk,expected.dk);assertSame(grad.dv,expected.dv)
        let visible=4*n*(n+1) div 2
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
        doAssert st.dpVectorKeys+st.dpScalarKeys==visible and st.scoreReplayKeys==0 and st.dpReplayKeys==0
        echo dtype,",",threads,",",n,",",width,",",groups,",",backend,",",mode,",",schedules[i],",",
          st.schedule,",",st.isa,",",rep,",",ms,",",st.scoreVectorKeys,",",st.scoreScalarKeys,",",
          st.workerChunks,",",st.queryChunks,",",st.kvChunks,",",st.waves,",",st.stagingBytes,",",
          st.correctionBytes,",",st.deltaBytes,",",st.queryNs,",",st.kvNs,",",st.kvVectorKeys,",",
          st.kvScalarKeys,",",st.tuning.phase,",",st.tuning.completed,",",st.scheduleTuning.phase,",",
          st.scheduleTuning.completed,",",st.scheduleTuning.chosen,",",st.scheduleTuning.groupsNs[0],",",
          st.scheduleTuning.groupsNs[1],",",st.scheduleTuning.groupsNs[2],",",st.scheduleTuning.splitNs[0],",",
          st.scheduleTuning.splitNs[1],",",st.scheduleTuning.splitNs[2]
  ctx.shutdown()

proc lot58Bench[F:SomeFloat](_:typedesc[F]) =
  # Focus on the measured MQA/GQA problem. MHA is a negative control;
  # 512 and 1024 tokens force bounded waves, rather than a quadratic buffer.
  for threads in [1,2,4,8]:
    for g in [1,2,4]:
      lot58Pair(64,128,g,threads,backendAuto,tgaCompensated,F)
  for threads in [1,4,8]:
    for g in [1,2]:
      lot58Pair(64,512,g,threads,backendAuto,tgaCompensated,F)
  lot58Pair(64,1024,1,4,backendAuto,tgaCompensated,F)
  for be in pairedBackends():
    if be!=backendAuto:
      for t in [1,4]:
        for policy in [tgaNative,tgaCompensated]:
          lot58Pair(128,128,1,t,be,policy,F)

# Fixed hardware ISA and same forward inputs: the layout is the only
# variable between explicit split arms. Include group baseline and real
# auto schedule to expose any loss from the new geometry admission.
proc identical59[F:SomeFloat](a,b:TypedAttentionGradients[F]) =
  for (x,y) in [(a.dq,b.dq),(a.dk,b.dk),(a.dv,b.dv)]:
    doAssert x.shape==y.shape
    for i in 0..<x.numel:
      when F is float64:doAssert cast[uint64](x.basePtr[i])==cast[uint64](y.basePtr[i])
      else:doAssert cast[uint32](x.basePtr[i])==cast[uint32](y.basePtr[i])

proc lot59Pair[F:SomeFloat](width,n,g,t:int;be:BackendKind;mode:TypedGradientAccumulation;_:typedesc[F]) =
  let q=patterned([1,4,n,width],3,F);let k=patterned([1,g,n,width],1,F)
  let v=patterned([1,g,n,width],2,F);let dy=patterned([1,4,n,width],4,F)
  let ctx=newExecutionContext(threads=t,backend=be,memoryLimit=128*1024*1024)
  withContext(ctx):
    const arms=[(tbsGroups,tblRows),(tbsSplit,tblRows),(tbsSplit,tblPairs),(tbsAuto,tblAuto)]
    const labels=["groups","rows","pairs","auto"]
    var caches:array[4,TypedAttentionCache[F]]
    var expected:TypedAttentionGradients[F]
    for i,arm in arms:
      caches[i]=typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
        gradientAccumulation=mode,backwardSchedule=arm[0],backwardLayout=arm[1],backwardTuning=tbtLegacy,backwardScalarTails=true,backwardDenseStaging=true,backwardScalarDelta=true)).cache
      let grad=typedAttentionBackward(caches[i],dy)
      if i==0:expected=grad
      else:identical59(grad,expected)
    for warm in 1..<12:
      for j in 0..<4:
        let i=(j+warm) mod 4
        discard typedAttentionBackward(caches[i],dy)
    for rep in 0..<5:
      for j in 0..<4:
        let i=if rep mod 2==0:(j+rep div 2) mod 4 else:(3-j+rep div 2) mod 4
        let start=getMonoTime()
        let grad=typedAttentionBackward(caches[i],dy)
        let ms=elapsed(start);let st=lastTypedAttentionBackwardStats()
        identical59(grad,expected)
        let visible=4*n*(n+1) div 2
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
        doAssert st.dpVectorKeys+st.dpScalarKeys==visible and st.scoreReplayKeys==0 and st.dpReplayKeys==0
        doAssert st.tuning.phase==otpBypass
        echo (when F is float64:"f64" else:"f32"),",",t,",",n,",",width,",",g,",",be,",",mode,",",labels[i],",",
          st.schedule,",",st.layout,",",st.isa,",",rep,",",ms,",",st.stagingBytes,",",st.waves,",",
          st.queryChunks,",",st.kvChunks,",",st.queryNs,",",st.kvNs,",",st.kvPairs,",",st.kvSingles,",",
          st.scoreVectorKeys+st.scoreScalarKeys,",",st.dpVectorKeys+st.dpScalarKeys,",",st.scheduleTuning.phase,",",
          st.scheduleTuning.completed,",",st.scheduleTuning.chosen,",",st.scheduleTuning.chosenLayout,",",st.scheduleTuning.arms,",",st.scheduleTuning.groupsNs[0],",",
          st.scheduleTuning.groupsNs[1],",",st.scheduleTuning.groupsNs[2],",",st.scheduleTuning.splitNs[0],",",
          st.scheduleTuning.splitNs[1],",",st.scheduleTuning.splitNs[2],",",
          st.scheduleTuning.pairNs[0],",",st.scheduleTuning.pairNs[1],",",st.scheduleTuning.pairNs[2]
  ctx.shutdown()

proc lot59Bench[F:SomeFloat](_:typedesc[F];quick:bool) =
  for be in pairedBackends():
    if be==backendAuto:continue
    for (n,width,g,t) in [(128,64,1,1),(128,64,1,4),(128,64,4,8),(512,64,1,4),
        (512,64,1,8),(512,64,2,8),(1024,64,1,4),(128,128,1,4),(512,128,1,4)]:
      if quick and (n==1024 or width==128 or g!=1):continue
      lot59Pair(width,n,g,t,be,tgaCompensated,F)
    if not quick:
      for (n,width,t) in [(128,64,1),(128,128,4),(512,64,4)]:
        lot59Pair(width,n,1,t,be,tgaNative,F)

# Lot 60: one shared geometry, actual backendAuto versus its legacy
# predecessor and every available fixed ISA/layout. Native tails have a
# historical scalar control; all samples must be bit-identical.
proc lot60Case[F:SomeFloat](n,width,g,t:int;_:typedesc[F]) =
  let q=patterned([1,4,n,width],3,F);let k=patterned([1,g,n,width],1,F)
  let v=patterned([1,g,n,width],2,F);let dy=patterned([1,4,n,width],4,F)
  type Arm=object
    ctx:ExecutionContext
    cache:TypedAttentionCache[F]
    label:string
    be:BackendKind
  var arms:seq[Arm]
  var expected:TypedAttentionGradients[F]
  let backends=pairedBackends()
  for be in backends:
    let ctx=newExecutionContext(threads=t,backend=be,memoryLimit=128*1024*1024)
    withContext(ctx):
      if be==backendAuto:
        for label in ["legacy","legacy-native","adaptive"]:
          let cfg=typedAttentionConfig(causal=true,backwardTuning=(if label=="adaptive":tbtJointCyclic else:tbtLegacy),
            backwardScalarTails=label=="legacy",backwardDenseStaging=true,backwardScalarDelta=true,backwardRecheckCalls=(if label=="adaptive":9 else:0))
          arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be))
      else:
        for (label,schedule,layout,scalar) in [
            ("groups",tbsGroups,tblRows,false),("rows",tbsSplit,tblRows,false),
            ("pairs",tbsSplit,tblPairs,false),("scalar-tail",tbsGroups,tblRows,true)]:
          if t==1 and schedule==tbsSplit:continue
          let cfg=typedAttentionConfig(causal=true,backwardSchedule=schedule,backwardLayout=layout,backwardScalarTails=scalar)
          arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be))
  # Independent scalar-tail group reference, not a sampled candidate.
  let referenceContext=if arms.len>3:arms[3].ctx else:arms[0].ctx
  withContext(referenceContext):
    expected=typedAttentionBackward(typedAttentionForward(q,k,v,typedAttentionConfig(causal=true,
      backwardSchedule=tbsGroups,backwardScalarTails=true)).cache,dy)
  proc sample(i,rep:int;phase:string) =
    let a=arms[i]
    withContext(a.ctx):
      let start=getMonoTime()
      let grad=typedAttentionBackward(a.cache,dy)
      let ms=elapsed(start);let st=lastTypedAttentionBackwardStats();let j=st.jointTuning
      identical59(grad,expected)
      let visible=4*n*(n+1) div 2
      doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
      doAssert st.dpVectorKeys+st.dpScalarKeys==visible and st.scoreReplayKeys==0 and st.dpReplayKeys==0
      doAssert st.stagingBytes<=TypedAttentionScratchLimit
      var sampleNs:int64
      if j.phase==jtpSample:
        sampleNs=j.initialNs[j.executedArm][(j.completed-1) div j.arms-1]
      elif j.phase==jtpProbeSample:
        let k=if j.probeCompleted==0:2 else:(j.probeCompleted-3) div 2
        sampleNs=j.probeNs[ord(j.executedArm==j.challenger)][k]
      echo (when F is float64:"f64" else:"f32"),",",t,",",n,",",width,",",g,",",a.be,",",a.label,",",phase,",",rep,",",ms,",",
        st.schedule,",",st.layout,",",st.isa,",",st.stagingBytes,",",st.waves,",",st.queryNs,",",st.kvNs,",",
        st.scoreTailKeys,",",st.dpTailKeys,",",st.scoreScalarKeys,",",st.dpScalarKeys,",",j.phase,",",j.arms,",",j.completed,",",
        j.chosenArm,",",j.executedArm,",",j.challenger,",",j.stableCalls,",",j.rechecks,",",j.probeCompleted,",",j.failures,",",sampleNs,",",st.scheduleTuning.phase,",",st.scheduleTuning.completed,",",st.tuning.phase,",",st.tuning.completed
  # Warm fixed arms twice. Capture each adaptive/legacy cold call;
  # stop as soon as the real calibrators settle (up to 36 samples).
  for rep in 0..<2:
    for i in 3..<arms.len:sample(i,rep,"warm")
  # The adaptive interval is deliberately shorter than production (9 vs
  # 64) so every eligible geometry exhibits at least one full probe.
  for rep in 0..<36:
    for j in 0..<3:
      let i=(j+rep) mod 3
      # Tiny/one-thread cases have no joint calibration; still capture
      # identical call counts for the historical and new policy.
      sample(i,rep,"cold")
  # Adaptive three-arm geometries may already have reached a probe.
  # Record a longer stream rather than silently dropping probe overhead.
  for rep in 0..<25:
    for j in 0..<arms.len:
      let i=if rep mod 2==0:(j+rep div 2) mod arms.len else:(arms.len-1-j+rep div 2) mod arms.len
      if i<3 or rep<9:sample(i,rep,(if i<3:"stream" else:"fixed"))
  for i in 0..<arms.len:
    if i==0 or arms[i].ctx!=arms[i-1].ctx:arms[i].ctx.shutdown()

proc lot60Bench[F:SomeFloat](_:typedesc[F];quick:bool) =
  for (n,width,g,t) in [(31,64,4,1),(65,128,1,4),(127,64,2,4),(128,64,1,4),
      (128,64,4,8),(257,128,1,4),(512,64,1,8),(512,64,2,8),(1024,64,1,4)]:
    if quick and n notin [31,128]:continue
    lot60Case(n,width,g,t,F)

# Matched fixed-ISA controls isolate delta and staging changes; the three
# auto portfolios isolate ranked from cyclic rechecks. Preserve full cold
# and stream traces, rather than deriving speedups from selected samples.
proc lot61Case[F:SomeFloat](n,m,width,g,t,window:int;causal:bool;_:typedesc[F]) =
  let q=patterned([1,4,n,width],3,F);let k=patterned([1,g,m,width],1,F)
  let v=patterned([1,g,m,width],2,F);let dy=patterned([1,4,n,width],4,F)
  type Arm=object
    ctx:ExecutionContext
    cache:TypedAttentionCache[F]
    label:string
    be:BackendKind
    dense,scalarDelta:bool
  var arms:seq[Arm]
  var expected:TypedAttentionGradients[F]
  let backends=pairedBackends()
  doAssert backends.len>1
  let autoCase=n==m and n in [128,512] and width==64 and causal and window==0
  for be in backends:
    if be==backendAuto and not autoCase:continue
    let ctx=newExecutionContext(threads=t,backend=be,memoryLimit=128*1024*1024)
    withContext(ctx):
      if be==backendAuto:
        for label in ["old","cyclic","ranked"]:
          let old=label=="old"
          let policy=if label=="ranked":tbtAdaptive else:tbtJointCyclic
          let cfg=typedAttentionConfig(causal=causal,window=window,backwardTuning=policy,
            backwardDenseStaging=old,backwardScalarDelta=old,backwardRecheckCalls=9,backwardStaging=tasRectangular)
          arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be,dense:old,scalarDelta:old))
      else:
        for (label,schedule,layout,dense,scalarDelta) in [
            ("groups-scalar",tbsGroups,tblRows,false,true),("groups-native",tbsGroups,tblRows,false,false),
            ("rows-dense",tbsSplit,tblRows,true,false),("rows-sparse",tbsSplit,tblRows,false,false),
            ("pairs-dense",tbsSplit,tblPairs,true,false),("pairs-sparse",tbsSplit,tblPairs,false,false)]:
          if t==1 and schedule==tbsSplit:continue
          let cfg=typedAttentionConfig(causal=causal,window=window,backwardSchedule=schedule,
            backwardLayout=layout,backwardDenseStaging=dense,backwardScalarDelta=scalarDelta,backwardStaging=tasRectangular)
          arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be,dense:dense,scalarDelta:scalarDelta))
  let autoCount=if autoCase:3 else:0
  # The reference belongs to a fixed ISA, no auto sample is consumed.
  withContext(arms[autoCount].ctx):
    expected=typedAttentionBackward(arms[autoCount].cache,dy)
  var visible,packed,liveTiles:int
  for i in 0..<n:
    let hi=if causal:m-n+i+1 else:m
    let lo=if causal and window>0:max(0,hi-window) else:0
    visible+=4*(hi-lo)
    packed+=4*(min(m,((hi+1) div 2)*2)-(lo div 2)*2)
    liveTiles+=4*((hi-1) div 64-lo div 64+1)
  proc sample(i,rep:int;phase:string) =
    let a=arms[i]
    withContext(a.ctx):
      let start=getMonoTime()
      let grad=typedAttentionBackward(a.cache,dy)
      let ms=elapsed(start);let st=lastTypedAttentionBackwardStats();let j=st.jointTuning
      identical59(grad,expected)
      doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
      doAssert st.dpVectorKeys+st.dpScalarKeys==visible
      doAssert st.scoreReplayKeys==0 and st.dpReplayKeys==0 and st.deltaReplayRows==0
      doAssert st.stagingBytes<=TypedAttentionScratchLimit
      doAssert st.deltaNativeRows==(if a.scalarDelta:0 else:4*n)
      if st.schedule==tbsSplit:
        doAssert st.stagingProbabilityWrites==(if a.dense:
          (if st.layout==tblRows:4*n*m+visible else:4*n*m)
          else:(if st.layout==tblRows:visible else:packed))
        doAssert st.producerTiles==(if a.dense:4*n*((m+63) div 64) else:liveTiles)
        doAssert st.producerEmptyTiles==st.producerTiles-liveTiles
      else:doAssert st.stagingProbabilityWrites==0 and st.producerTiles==0
      var ns:int64
      if j.phase==jtpSample:ns=j.initialNs[j.executedArm][(j.completed-1) div j.arms-1]
      elif j.phase==jtpProbeSample:
        let k=if j.probeCompleted==0:2 else:(j.probeCompleted-3) div 2
        ns=j.probeNs[ord(j.executedArm==j.challenger)][k]
      echo (when F is float64:"f64" else:"f32"),",",t,",",n,",",m,",",width,",",g,",",window,",",ord(causal),",",
        a.be,",",a.label,",",phase,",",rep,",",ms,",",st.schedule,",",st.layout,",",st.isa,",",
        st.stagingBytes,",",st.waves,",",st.queryNs,",",st.kvNs,",",st.stagingProbabilityWrites,",",
        st.producerTiles,",",st.producerEmptyTiles,",",st.deltaNativeRows,",",j.phase,",",j.arms,",",
        j.completed,",",j.chosenArm,",",j.executedArm,",",j.challenger,",",j.rechecks,",",j.probeCompleted,",",j.failures,",",ns
  for rep in 0..<2:
    for i in autoCount..<arms.len:sample(i,rep,"warm")
  if autoCase:
    for rep in 0..<36:
      for j in 0..<autoCount:sample((j+rep) mod autoCount,rep,"cold")
  for rep in 0..<(if autoCase:34 else:9):
    for j in 0..<arms.len:
      let i=if rep mod 2==0:(j+rep div 2) mod arms.len else:(arms.len-1-j+rep div 2) mod arms.len
      if i<autoCount or rep<9:sample(i,rep,(if i<autoCount:"stream" else:"fixed"))
  for i in 0..<arms.len:
    if i==0 or arms[i].ctx!=arms[i-1].ctx:arms[i].ctx.shutdown()

proc lot61Bench[F:SomeFloat](_:typedesc[F];quick:bool) =
  for (n,m,width,g,t,window,causal) in [
      (31,31,64,4,1,0,true),(65,65,128,1,4,0,true),(128,128,64,1,4,0,true),
      (128,128,64,4,8,0,true),(257,257,128,1,4,0,true),(512,512,64,1,8,0,true),
      (512,512,64,2,8,0,true),(1024,1024,64,1,4,0,true),(129,513,64,1,4,17,true),
      (65,513,64,2,8,1,true),(65,129,64,2,4,0,false),(17,19,64,2,4,1,true)]:
    if quick and not (n in [31,128,17] or (n==65 and m==513)):continue
    lot61Case(n,m,width,g,t,window,causal,F)


# Lot 62: only one dtype per output keeps the proof comfortably bounded.
# Fixed controls isolate layout, compaction, and full-span specialization.
# Auto compares the exact lot-61 rectangular policy versus production.
proc lot62Case[F:SomeFloat](n,m,width,g,t,window:int;causal:bool;_:typedesc[F];lot63=false) =
  let q=patterned([1,4,n,width],3,F);let k=patterned([1,g,m,width],1,F)
  let v=patterned([1,g,m,width],2,F);let dy=patterned([1,4,n,width],4,F)
  type Arm=object
    ctx:ExecutionContext
    cache:TypedAttentionCache[F]
    label:string
    be:BackendKind
  var arms:seq[Arm]
  var expected:TypedAttentionGradients[F]
  let backends=pairedBackends()
  doAssert backends.len>1
  # The 36+34 diagnostic stream is only necessary for geometries where
  # some old/new auto arm can be admitted; one-thread and tiny shapes
  # collect nine matched actual auto calls without forced probes.
  let longAuto=t>1 and 4*n>=t*4 and g<=t div 2 and
    ((float64(4*n)*float64(if window>0:window else:m)*float64(2*width)>=1_000_000 and
      (not lot63 or window==0 or (window>=32 and window>=m div 4))) or
     (window>0 and min(n,window+1)<=n div 2 and float64(4*n)*float64(window)*float64(2*width)>=262144))
  for be in backends:
    let ctx=newExecutionContext(threads=t,backend=be,memoryLimit=192*1024*1024)
    withContext(ctx):
      if be==backendAuto:
        if lot63:
          var modes=[("legacy",(if causal:tasAuto else:tasFullSpan),tbtJointRankedLegacy,0),
                     ("auto",tasAuto,tbtAdaptive,0),("aa",tasAuto,tbtAdaptive,1)].toSeq
          if not causal:modes.add(("legacy-rect",tasAuto,tbtJointRankedLegacy,0))
          for (label,staging,tuning,replica) in modes:
            let cfg=typedAttentionConfig(causal=causal,window=window,backwardStaging=staging,
              backwardTuning=tuning,backwardTuneReplica=replica,backwardRecheckCalls=9)
            arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be))
        else:
          for (label,staging) in [("old",tasRectangular),("auto",(if causal:tasAuto else:tasFullSpan))]:
            let cfg=typedAttentionConfig(causal=causal,window=window,backwardStaging=staging,
              backwardTuning=tbtJointRankedLegacy,backwardRecheckCalls=9)
            arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be))
      else:
        for (label,schedule,layout,staging,dense) in [
            ("groups",tbsGroups,tblRows,tasRectangular,false),
            ("rows-rect",tbsSplit,tblRows,tasRectangular,false),
            ("pairs-rect",tbsSplit,tblPairs,tasRectangular,false),
            ("rows-new",tbsSplit,tblRows,(if window>0:tasCompact else:tasFullSpan),false),
            ("pairs-new",tbsSplit,tblPairs,(if window>0:tasCompact else:tasFullSpan),false),
            ("rows-dense",tbsSplit,tblRows,tasRectangular,true),
            ("pairs-dense",tbsSplit,tblPairs,tasRectangular,true)]:
          if t==1 and schedule==tbsSplit:continue
          if dense and causal:continue
          if window==0 and causal and label in ["rows-new","pairs-new"]:continue
          let cfg=typedAttentionConfig(causal=causal,window=window,backwardSchedule=schedule,
            backwardLayout=layout,backwardStaging=staging,backwardDenseStaging=dense)
          arms.add(Arm(ctx:ctx,cache:typedAttentionForward(q,k,v,cfg).cache,label:label,be:be))
        # A/A fixed control uses the very same cache and context, so
        # any measured difference is sampling/load noise, not arithmetic.
        if lot63:
          for i in 0..<arms.len:
            let a=arms[i]
            if a.be==be and a.label=="groups":
              arms.add(Arm(ctx:a.ctx,cache:a.cache,label:"groups-repeat",be:a.be))
              break
  let autoCount=if lot63:(if causal:3 else:4) else:2
  withContext(arms[autoCount].ctx):
    expected=typedAttentionBackward(arms[autoCount].cache,dy)
  var visible,packed,liveTiles:int
  for i in 0..<n:
    let hi=if causal:m-n+i+1 else:m
    let lo=if causal and window>0:max(0,hi-window) else:0
    visible+=4*(hi-lo)
    packed+=4*(min(m,((hi+1) div 2)*2)-(lo div 2)*2)
    liveTiles+=4*((hi-1) div 64-lo div 64+1)
  proc sample(i,rep:int;phase:string) =
    let a=arms[i]
    withContext(a.ctx):
      let start=getMonoTime()
      let grad=typedAttentionBackward(a.cache,dy)
      let ms=elapsed(start);let st=lastTypedAttentionBackwardStats();let j=st.jointTuning
      identical59(grad,expected)
      doAssert st.scoreVectorKeys+st.scoreScalarKeys==visible
      doAssert st.dpVectorKeys+st.dpScalarKeys==visible
      doAssert st.scoreReplayKeys==0 and st.dpReplayKeys==0 and st.deltaReplayRows==0
      doAssert st.stagingBytes<=TypedAttentionScratchLimit and st.deltaNativeRows==4*n
      if st.schedule==tbsSplit:
        let dense=a.label.endsWith("-dense")
        doAssert st.stagingProbabilityWrites==(if dense:
          (if st.layout==tblRows:4*n*m+visible else:4*n*m)
          else:(if st.layout==tblRows:visible else:packed))
        doAssert st.producerTiles==(if dense:4*n*((m+63) div 64) else:liveTiles)
        doAssert st.producerEmptyTiles==st.producerTiles-liveTiles
        doAssert 2*st.kvPairs+st.kvSingles+st.kvSkippedKeys==g*m
        if st.compactStaging:
          doAssert window>0 and a.label notin ["old","rows-rect","pairs-rect"]
        if st.fullSpanStaging:doAssert not causal and not dense
        if lot63:doAssert st.fullSpanStaging==(not causal and a.label in ["legacy","rows-new","pairs-new"])
      else:
        doAssert st.stagingBytes==0 and st.stagingProbabilityWrites==0 and st.producerTiles==0
      echo (when F is float64:"f64" else:"f32"),",",t,",",n,",",m,",",width,",",g,",",window,",",ord(causal),",",
        a.be,",",a.label,",",phase,",",rep,",",ms,",",st.schedule,",",st.layout,",",st.isa,",",
        st.stagingBytes,",",st.waves,",",st.queryNs,",",st.kvNs,",",st.stagingProbabilityWrites,",",
        st.producerTiles,",",st.producerEmptyTiles,",",st.deltaNativeRows,",",ord(st.compactStaging),",",ord(st.fullSpanStaging),",",
        st.kvPairs,",",st.kvSingles,",",st.kvSkippedKeys,",",j.phase,",",j.arms,",",j.completed,",",j.chosenArm,",",j.executedArm,",",j.challenger,",",j.rechecks,",",j.failures
  for rep in 0..<2:
    for i in autoCount..<arms.len:sample(i,rep,"warm")
  # 36 cold calls for all actual auto configurations (even bypass),
  # but no expensive long calibration for obviously tiny cases.
  for rep in 0..<(if longAuto:36 else:12):
    for j in 0..<autoCount:
      let i=if not lot63:(j+rep) mod autoCount
            elif rep mod 2==0:(j+rep div 2) mod autoCount
            else:(autoCount-1-j+rep div 2) mod autoCount
      sample(i,rep,"cold")
  let fixedReps=if lot63:12 else:9
  for rep in 0..<(if longAuto:(if lot63:54 else:34) else:fixedReps):
    for j in 0..<arms.len:
      let i=if rep mod 2==0:(j+rep div 2) mod arms.len else:(arms.len-1-j+rep div 2) mod arms.len
      if i<autoCount or rep<fixedReps:sample(i,rep,(if i<autoCount:"stream" else:"fixed"))
  for i in 0..<arms.len:
    if i==0 or arms[i].ctx!=arms[i-1].ctx:arms[i].ctx.shutdown()

proc lot62Bench[F:SomeFloat](_:typedesc[F];quick:bool) =
  for (n,m,width,g,t,window,causal) in [
      (31,31,64,4,1,0,true),(65,65,128,1,4,0,true),(128,128,64,1,4,0,true),
      (128,128,64,4,8,0,true),(257,257,128,1,4,0,true),(512,512,64,1,8,0,true),
      (1024,1024,64,1,4,0,true),(129,513,64,1,4,17,true),(65,513,64,2,8,1,true),
      (513,2049,64,1,8,17,true),(257,1025,128,2,4,65,true),
      (65,129,64,2,4,0,false),(257,513,64,2,8,0,false),(17,19,64,2,4,1,true)]:
    if quick and not (n in [31,129,17] or (n==65 and m in [129,513])):continue
    lot62Case(n,m,width,g,t,window,causal,F)

proc lot63Bench[F:SomeFloat](_:typedesc[F];quick:bool) =
  for (n,m,width,g,t,window,causal) in [
      (31,31,64,4,1,0,true),(512,512,64,1,8,0,true),(1024,1024,64,1,4,0,true),
      (65,129,64,2,4,0,false),(257,513,64,2,8,0,false),
      (129,513,64,1,4,17,true),(65,513,64,2,8,1,true),(513,2049,64,1,8,17,true),
      (257,1025,128,2,4,65,true),
      (127,513,64,1,4,4,true),(128,513,64,1,4,4,true),
      (65,129,64,1,4,31,true),(65,129,64,1,4,32,true)]:
    if quick and not (n==31 or n==127 or n==128 or n==65 and m==129):continue
    lot62Case(n,m,width,g,t,window,causal,F,lot63=true)

# Lot64: identical cache and actual VJP, two independent calibration
# replicas of both policies and fixed groups A/A. Production recheck=64;
# 116 rounds includes a complete recheck for even the six-arm legacy.
proc lot64Tuner[F:SomeFloat](seed:int;_:typedesc[F]) =
  for (n,m,width,groups,threads,window,causal) in [
      (31,31,64,4,1,0,true),(512,512,64,1,8,0,true),
      (257,513,64,2,8,0,false),(129,513,64,1,4,17,true),
      (127,513,64,1,4,4,true),(128,513,64,1,4,4,true),
      (65,129,64,1,4,31,true),(65,129,64,1,4,32,true)]:
    let q=patterned([1,4,n,width],seed+3,F);let k=patterned([1,groups,m,width],seed+1,F)
    let v=patterned([1,groups,m,width],seed+2,F);let dy=patterned([1,4,n,width],seed+4,F)
    let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
    withContext(ctx):
      var caches:array[6,TypedAttentionCache[F]]
      let fixed=typedAttentionForward(q,k,v,typedAttentionConfig(causal=causal,window=window,backwardSchedule=tbsGroups)).cache
      for i in 0..<4:
        let policy=if i<2:tbtAdaptive else:tbtAnchored
        caches[i]=typedAttentionForward(q,k,v,typedAttentionConfig(causal=causal,window=window,
          backwardTuning=policy,backwardTuneReplica=i mod 2+1)).cache
      caches[4]=fixed;caches[5]=fixed
      let expected=typedAttentionBackward(fixed,dy)
      for rep in 0..<116:
        for j in 0..<6:
          let i=if rep mod 2==0:(j+rep div 2) mod 6 else:(5-j+rep div 2) mod 6
          let start=getMonoTime()
          let grad=typedAttentionBackward(caches[i],dy)
          let ms=elapsed(start);let st=lastTypedAttentionBackwardStats();let a=st.jointTuning
          identical59(grad,expected)
          doAssert st.stagingBytes<=TypedAttentionScratchLimit
          if i in 2..3 and a.arms>0:doAssert a.arms==2 and a.completed<=12
          echo (when F is float64:"f64" else:"f32"),",",seed,",",n,",",m,",",width,",",groups,",",
            threads,",",window,",",ord(causal),",",i,",",rep,",",ms,",",st.isa,",",st.schedule,",",st.layout,",",
            st.stagingBytes,",",a.phase,",",a.arms,",",a.completed,",",a.chosenArm,",",a.executedArm,",",a.rechecks,",",a.failures
    ctx.shutdown()

proc lot64Norm[F:SomeFloat](_:typedesc[F]) =
  for n in [1,64,512]:
    for width in [65,257,1025]:
      let x=patterned([n,width],7,F);let g=onesOf[F]([width]);let beta=patterned([width],13,F)
      for threads in [1,4,8]:
        let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
        withContext(ctx):
          for capture in [false,true]:
            let refs=[typedLayerNormForward(x,g,beta,capture=capture).output,
                      typedLayerNormForward(x,g,beta,capture=capture,accurateForward=true).output]
            for rep in -2..<12:
              for j in 0..1:
                let i=if rep mod 2==0:j else:1-j
                let start=getMonoTime()
                let result=typedLayerNormForward(x,g,beta,capture=capture,accurateForward=i==1)
                let ms=elapsed(start)
                assertSame(result.output,refs[i])
                if rep>=0:echo (when F is float64:"f64" else:"f32"),",",n,",",width,",",threads,",",
                  ord(capture),",",i,",",rep,",",ms,",",ctx.memoryPeakUsed
        ctx.shutdown()

proc lot65Small[F:SomeFloat](seed:int;_:typedesc[F];boundary=false;extension=false) =
  const dt=(when F is float64:"f64" else:"f32")
  let widths =
    if boundary or extension: @[3,16,17,65,257,513,1023,1024,1025,1026]
    else: @[1,3,4,7,8,15,16,17,31,32,33,63,64,65,127,128,129,257,513,1025]
  let rows=
    if extension: @[1,7,8,9,10,16,32,64,128]
    elif boundary: @[1,7,8,9,10,16,32,64]
    else: @[1,2,4,8,9]
  # End-to-end raw API: preallocation checks, dispatch, context and output
  #/cache allocations included. Four arms = two repeats of each policy;
  # balance every position in each four-repetition block.
  for n in rows:
    for w in widths:
      let x=patterned([n,w],seed,F);let g=patterned([w],seed+3,F);let beta=patterned([w],seed+13,F)
      for threads in [1,4,8]:
        let ctx=newExecutionContext(threads=threads,memoryLimit=128*1024*1024)
        withContext(ctx):
          for capture in [false,true]:
            let refOut=typedLayerNormForward(x,g,beta,capture=capture,accurateForward=true,preciseSmallRows=extension).output
            let iters=max(4,min(128,8192 div (n*w)))
            for rep in -4..<12:
              for j in 0..<4:
                let arm=(j+rep+4+seed) mod 4
                var outp:TensorOf[F]
                let start=getMonoTime()
                for k in 0..<iters:
                  outp=typedLayerNormForward(x,g,beta,capture=capture,accurateForward=true,
                    preciseSmallRows=extension or arm>=2,extendPreciseNormRows=extension and arm>=2).output
                let ms=elapsed(start)/float64(iters)
                exactNormBits(outp,refOut)
                if rep>=0:echo "api,",dt,",",seed,",",n,",",w,",",threads,",",ord(capture),",",backendAuto,",",ctx.isa,",",
                  arm,",",rep,",",iters,",",ms,",",ctx.memoryPeakUsed
        ctx.shutdown()
  if boundary or extension:return
  # Low-level native kernel timings: no API, validation or allocation in
  # the timed interval. Include forced hardware-backed ISA controls.
  for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    let resolved=resolveBackend(backend)
    if backend in {backendAvx2,backendAvx512,backendNeon} and resolved!=
        (case backend
         of backendAvx2:isaAvx2Fma
         of backendAvx512:isaAvx512Fma
         of backendNeon:isaNeon
         else:isaScalar):continue
    let ctx=newExecutionContext(threads=1,backend=backend)
    withContext(ctx):
      for w in widths:
        let x=patterned([1,w],seed,F);let g=patterned([w],seed+3,F);let b=patterned([w],seed+13,F)
        let old=accurateNormKernel(F is float64)
        let fast=accurateNormKernel(F is float64,w)
        if old==nil or fast==nil:continue
        let y=emptyOf[F]([1,w]);let hat=emptyOf[F]([1,w]);let inv=emptyOf[F]([1])
        let reference=emptyOf[F]([1,w]);let refHat=emptyOf[F]([1,w]);let refInv=emptyOf[F]([1])
        let iters=max(16,min(4096,32768 div w))
        for capture in [false,true]:
          let hp=if capture:cast[pointer](hat.basePtr) else:nil
          let ip=if capture:cast[pointer](inv.basePtr) else:nil
          doAssert old(x.basePtr,g.basePtr,b.basePtr,reference.basePtr,refHat.basePtr,refInv.basePtr,w.int64,1,1,1,1e-5)==1
          for rep in -4..<12:
            for j in 0..<4:
              let arm=(j+rep+4+seed) mod 4
              let kernel=if arm>=2:fast else:old
              let start=getMonoTime()
              for k in 0..<iters:
                doAssert kernel(x.basePtr,g.basePtr,b.basePtr,y.basePtr,hp,ip,w.int64,1,1,1,1e-5)==1
              let ms=elapsed(start)/float64(iters)
              exactNormBits(y,reference)
              if capture:exactNormBits(hat,refHat);exactNormBits(inv,refInv)
              if rep>=0:echo "kernel,",dt,",",seed,",1,",w,",1,",ord(capture),",",backend,",",ctx.isa,",",
                arm,",",rep,",",iters,",",ms,",",ctx.memoryPeakUsed
    ctx.shutdown()

# Lot66 direct, paired ISA comparison. Both pointers are verified outside
# the timing interval. No context switches or dispatch inside native calls.
proc lot66Isa[F:SomeFloat](seed:int;_:typedesc[F]) =
  const dt=(when F is float64:"f64" else:"f32")
  if resolveBackend(backendAuto)!=isaAvx512Fma or resolveBackend(backendAvx2)!=isaAvx2Fma:return
  let wideCtx=newExecutionContext(threads=1,backend=backendAvx512)
  let narrowCtx=newExecutionContext(threads=1,backend=backendAvx2)
  let ctx=newExecutionContext(threads=1,memoryLimit=128*1024*1024)
  withContext(ctx):
    for w in [16,17,31,32,33,63,64,65,127,128,129,257,513,1023,1024,1025,1026]:
      var wide,narrow:AccurateNormKernel
      withContext(wideCtx):
        wide=accurateNormKernel(F is float64,w,true)
      withContext(narrowCtx):
        narrow=accurateNormKernel(F is float64,w,true)
      doAssert wide!=nil and narrow!=nil and wide!=narrow
      let x=patterned([1,w],seed,F);let g=patterned([w],seed+3,F);let b=patterned([w],seed+13,F)
      let y=emptyOf[F]([1,w]);let hat=emptyOf[F]([1,w]);let inv=emptyOf[F]([1])
      let reference=emptyOf[F]([1,w]);let refHat=emptyOf[F]([1,w]);let refInv=emptyOf[F]([1])
      let iters=max(16,min(4096,32768 div w))
      doAssert wide(x.basePtr,g.basePtr,b.basePtr,reference.basePtr,refHat.basePtr,refInv.basePtr,w.int64,1,1,1,1e-5)==1
      for capture in [false,true]:
        let hp=if capture:cast[pointer](hat.basePtr) else:nil
        let ip=if capture:cast[pointer](inv.basePtr) else:nil
        for rep in -4..<12:
          for j in 0..<4:
            let arm=(j+rep+4+seed) mod 4
            let kernel=if arm>=2:narrow else:wide
            let start=getMonoTime()
            for k in 0..<iters:
              doAssert kernel(x.basePtr,g.basePtr,b.basePtr,y.basePtr,hp,ip,w.int64,1,1,1,1e-5)==1
            let ms=elapsed(start)/float64(iters)
            exactNormBits(y,reference)
            if capture:exactNormBits(hat,refHat);exactNormBits(inv,refInv)
            if rep>=0:echo "isa,",dt,",",seed,",1,",w,",1,",ord(capture),",",backendAuto,",",ctx.isa,",",
              arm,",",rep,",",iters,",",ms,",",ctx.memoryPeakUsed
  wideCtx.shutdown();narrowCtx.shutdown();ctx.shutdown()

# Direct repeated verification cost (warm verified cache vs actual probe).
# The first call is not a claim about cold-start latency.
proc lot66Dispatch(seed:int) =
  let isa=resolveBackend(backendAuto)
  let expected=resolveForcedIsa(isa)
  doAssert cachedKernelIsa(isa)==expected
  const iters=512
  for rep in -4..<12:
    for j in 0..<4:
      let arm=(j+rep+4+seed) mod 4
      let start=getMonoTime()
      for k in 0..<iters:
        if arm>=2:doAssert cachedKernelIsa(isa)==expected
        else:doAssert resolveForcedIsa(isa)==expected
      let ms=elapsed(start)/float64(iters)
      if rep>=0:echo "dispatch,none,",seed,",1,0,1,0,",backendAuto,",",isa,",",
        arm,",",rep,",",iters,",",ms,",0"

# Explicit supported ISAs only: compare kernels at a fixed vector width.
# The separate LM benchmark retains normal auto-selection and its tuner.
const gemvGrid = [
  (1,127,129,false), (1,128,128,false), (1,256,256,false),
  (1,512,256,false), (1,512,512,false), (1,512,768,false),
  (1,768,512,false), (1,513,575,false), (1,768,768,false),
  (1,1024,1024,false), (1,1536,1536,false), (1,2048,2048,false),
  (2,256,256,false), (4,256,256,false),
  (1,512,128,true), (1,512,1025,true), (1,1024,2048,true)]
const grid69 = [
  (1,127,64,false),(1,128,63,false),(1,128,64,false),(1,128,65,false),
  (1,129,64,false),(1,64,128,false),(1,127,129,false),(1,128,128,false),
  (1,256,256,false),(1,512,255,false),(1,512,256,false),(1,512,257,false),
  (1,512,512,false),(1,512,768,false),(1,768,512,false),(1,513,575,false),
  (1,768,768,false),(1,1024,1024,false),(1,2048,2048,false),
  (2,256,256,false),(4,256,256,false),(1,128,64,true),(1,512,1025,true)]
const gemvArms = [tgvLegacy,tgvLegacy,tgvBlocked,tgvParallel,tgvAdaptive,tgvAdaptive]

proc benchGemv[F:SomeFloat](seed:int; _:typedesc[F]; budget=0) =
  let lot69=budget>0
  const dtype=(when F is float64:"f64" else:"f32")
  var backends=pairedBackends()
  if backends.len>1:backends.delete(0)
  let available=backends.mapIt($it).join("|")
  for be in backends:
    for threads in (if lot69: @[budget] else: @[1,2,4,8]):
      for (m,k,n,transposed) in (if lot69: @grid69 else: @gemvGrid):
        let a=patterned([m,k],seed,F)
        let b=if transposed:unsafeTranspose(patterned([n,k],seed+3,F))
              else:patterned([k,n],seed+3,F)
        let ctx=newExecutionContext(threads=threads,backend=be,memoryLimit=16*1024*1024)
        withContext(ctx):
          for accurate in [false,true]:
            let iters=max(1,131072 div (m*k*n))
            let reference=if accurate:matmulProductAccurate(a,b) else:matmulAs(a,b,F,F,F)
            var traces:array[TypedGemvPolicy,string]
            if lot69 and m==1 and k*n>131072 and threads>1:
              benchmarkLot68=false
              # Exclude online trials from steady-state samples, yet retain
              # the selected count, phase and trial count in every receipt.
              for mode in [tgvParallel,tgvAdaptive]:
                for z in 0..<16:
                  let warm=if accurate:matmulProductAccurate(a,b,gemv=mode)
                           else:matmulAs(a,b,F,F,F,gemv=mode)
                  exactNormBits(warm,reference)
                  let sample=lastTypedContractionStats()
                  if sample.scheduling.phase notin {otpWarmup,otpSample}:break
                  if z>0:traces[mode].add("|")
                  traces[mode].add($sample.tileTasks & "/" & $sample.scheduling.elapsedNs)
            # Williams order balances execution position and predecessor.
            for rep in -2..<6:
              for pos in [0,1,5,2,4,3]:
                let arm=(pos+rep+seed+6) mod gemvArms.len
                let policy=if lot69:arms69[arm] else:gemvArms[arm]
                benchmarkLot68=not lot69 or arm==1
                var y:TensorOf[F]
                resetTensorAllocationCount()
                let start=getMonoTime()
                for it in 0..<iters:
                  y=if accurate:matmulProductAccurate(a,b,gemv=policy)
                    else:matmulAs(a,b,F,F,F,gemv=policy)
                let ns=(getMonoTime()-start).inNanoseconds
                let allocations=tensorAllocationCount()
                let st=lastTypedContractionStats()
                exactNormBits(y,reference)
                doAssert allocations==iters and st.nativeCells+st.scalarCells==m*n
                doAssert st.tuning.phase==otpBypass and st.replayedCells==0
                if rep>=0:
                  let extra=if lot69: "," & $st.kv64Cells & "," & $st.scheduling.phase &
                    "," & $st.scheduling.completed & "," & $st.scheduling.limit & "," &
                    (if rep==0 and arm in [3,4]:traces[policy] else:"") else:""
                  let label=if lot69:label69(arm) else: $policy
                  echo dtype,",",seed,",",threads,",",be,",",available,",",ctx.isa,",",m,",",k,",",n,",",
                    ord(transposed),",",ord(accurate),",",arm,",",label,",",rep,",",iters,",",ns,",",
                    allocations,",",ctx.memoryPeakUsed,",",st.isa,",",st.nativeCells,",",
                    st.scalarCells,",",st.replayedCells,",",st.tileTasks,",",st.blockedCells,extra
        ctx.shutdown()

proc benchPool(seed:int) =
  # Dispatch plus synchronous join, no arithmetic. The serial measurement
  # calls the same closure directly, as the one-task GEMV path does.
  for threads in [1,2,4,8]:
    let ctx=newExecutionContext(threads=threads)
    withContext(ctx):
      var marks:array[8,array[16,int]]
      let dest=addr marks
      proc touch(lo,hi:int) {.gcsafe.} =
        for i in lo..<hi:inc dest[][i][0]
      const iters=64
      for rep in -2..<24:
        let start=getMonoTime()
        for it in 0..<iters:
          if threads==1:touch(0,1)
          else:parallelForChunks(threads,touch)
        let ns=(getMonoTime()-start).inNanoseconds
        for i in 0..<threads:doAssert marks[i][0]==(rep+3)*iters
        if rep>=0:echo seed,",",threads,",",rep,",",iters,",",ns
    ctx.shutdown()

when defined(nimmlLot73Bench):
  if paramStr(1)=="--lot73-backends":
    for be in pairedBackends():echo be
  elif paramStr(1)=="--lot73-model":
    doAssert paramCount()==12
    let d=parseInt(paramStr(3))
    let seed=parseInt(paramStr(2))
    doAssert d in [112,120,128,136,512,768] and paramStr(5) in ["native","precise"]
    if paramStr(4)=="f32":
      benchLanguage(float32,decodeSmall=true,decodeWidth=d,decodeSeed=seed,
        gemvAccurate=paramStr(5)=="precise")
    else:
      doAssert paramStr(4)=="f64"
      benchLanguage(float64,decodeSmall=true,decodeWidth=d,decodeSeed=seed,
        gemvAccurate=paramStr(5)=="precise")
  else:quit("unknown lot 73 comparison",2)
  if paramCount()>0:quit(0)
elif defined(nimmlLot72Bench):
  case paramStr(1)
  of "--lot72-backends":
    for be in pairedBackends():echo be
  of "--lot72-pages":
    doAssert paramCount()==3
    pages72(paramStr(2),parseInt(paramStr(3)),float32)
    pages72(paramStr(2),parseInt(paramStr(3)),float64)
  of "--lot72-model":
    doAssert paramCount()==11
    let d=parseInt(paramStr(3))
    let seed=parseInt(paramStr(2))
    doAssert d in [112,120,128,136,512,768] and paramStr(5) in ["native","precise"]
    if paramStr(4)=="f32":
      benchLanguage(float32,decodeSmall=true,decodeWidth=d,decodeSeed=seed,
        gemvAccurate=paramStr(5)=="precise")
    else:
      doAssert paramStr(4)=="f64" and paramStr(5)=="precise"
      benchLanguage(float64,decodeSmall=true,decodeWidth=d,decodeSeed=seed,gemvAccurate=true)
  else:quit("unknown lot 72 comparison",2)
  if paramCount()>0:quit(0)
elif defined(nimmlLot71Bench):
  case paramStr(1)
  of "--lot71-backends":
    for be in pairedBackends():echo be
  of "--lot71-pool":pool71(parseInt(paramStr(2)))
  of "--lot71-tail":
    tail71(parseInt(paramStr(2)),float32)
    tail71(parseInt(paramStr(2)),float64)
  of "--lot71-session":
    doAssert paramCount()==9 and paramStr(2) in ["native","kv","small"]
    let width=parseInt(paramStr(4))
    let seed=parseInt(paramStr(3))
    doAssert paramStr(5) in ["f32","f64"]
    doAssert (if paramStr(2)=="small":width in [112,120,128,136] else:width==512)
    if paramStr(5)=="f32":
      benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed,
        gemvAccurate=paramStr(2)!="native")
    else:
      doAssert paramStr(2)!="native"
      benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed,
        gemvAccurate=paramStr(2)=="small")
  else:quit("invalid lot 71 mode",2)
  if paramCount()>0:quit(0)

when defined(nimmlLot70Bench):
  if paramCount()==1 and paramStr(1)=="--lot70-backends":
    for be in pairedBackends():echo be
  elif paramCount()==2 and paramStr(1)=="--lot70-pool":
    echo "seed,threads,rep,iters,elapsed_ns"
    benchPool(parseInt(paramStr(2)))
  elif paramCount()==3 and paramStr(1)=="--lot70-micro":
    let seed=parseInt(paramStr(2))
    let budget=parseInt(paramStr(3))
    doAssert budget in [1,2,4,8]
    benchMicro70(seed,budget,float32)
    benchMicro70(seed,budget,float64)
  elif paramCount()==11 and paramStr(1)=="--lot70-session":
    let seed=parseInt(paramStr(2))
    let width=parseInt(paramStr(3))
    let accurate=parseInt(paramStr(5))==1
    doAssert width in [128,256,512,768] and paramStr(5) in ["0","1"]
    case paramStr(4)
    of "f32":benchLanguage(float32,decodeSmall=true,decodeWidth=width,
      decodeSeed=seed,gemvAccurate=accurate)
    of "f64":benchLanguage(float64,decodeSmall=true,decodeWidth=width,
      decodeSeed=seed,gemvAccurate=accurate)
    else:quit("invalid dtype",2)
  else:quit("invalid lot 70 mode",2)
  if paramCount()>0:quit(0)

if (paramCount()==2 and paramStr(1)=="--lot68-gemv") or
    (paramCount()==3 and paramStr(1)=="--lot69-gemv"):
  let budget=if paramCount()==3:parseInt(paramStr(3)) else:0
  doAssert paramCount()==2 or budget in [1,2,4,8]
  let seed=parseInt(paramStr(2))
  echo "dtype,seed,threads,backend,available,requested_isa,m,k,n,transposed,accurate,arm,policy,rep,iters,elapsed_ns,allocations,peak_bytes,isa,native_cells,scalar_cells,replayed_cells,tile_tasks,blocked_cells",
    (if budget>0:",kv64_cells,schedule,completed,limit,trials" else:"")
  benchGemv(seed,float32,budget)
  benchGemv(seed,float64,budget)
elif paramCount()==2 and paramStr(1)=="--lot68-pool":
  echo "seed,threads,rep,iters,elapsed_ns"
  benchPool(parseInt(paramStr(2)))
elif paramCount()==4 and paramStr(1) in ["--lot68-lm","--lot68-profile","--lot69-lm","--lot69-profile"]:
  let lot69=paramStr(1).startsWith("--lot69-")
  doAssert paramStr(1).endsWith("-profile")==defined(nimmlForwardProfile)
  let seed=parseInt(paramStr(2))
  let width=parseInt(paramStr(3))
  let accurate=parseInt(paramStr(4))==1
  doAssert width in [128,256,512,768] and paramStr(4) in ["0","1"]
  var header="phase,dtype,seed,threads,width,prefix,arm,rep,"
  if lot69:header.add("policy,position,")
  header.add("accurate,allocations,")
  when defined(nimmlForwardProfile):
    header.add("elapsed_ns,peak_bytes")
    for phase in TypedForwardPhase:
      header.add("," & $phase & "_calls," & $phase & "_ns")
    for phase in TypedForwardPhase:
      if phase in TypedForwardAffinePhases:
        for field in ["native_calls","native_cells","scalar_cells","replayed_cells","tile_tasks","blocked_cells"]:
          header.add("," & $phase & "_" & field)
        if lot69:
          for field in ["kv64_cells","tuning_calls","settled_calls"]:header.add("," & $phase & "_" & field)
        for isa in CpuIsa:header.add("," & $phase & "_" & $isa)
  else:header.add("ms,peak_bytes")
  echo header
  benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed,
    compareGemv=true,gemvAccurate=accurate,lot69=lot69)
  benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed,
    compareGemv=true,gemvAccurate=accurate,lot69=lot69)
elif paramCount()==2 and paramStr(1)=="--lot67-norm":
  let seed=parseInt(paramStr(2))
  echo "phase,dtype,seed,rows,width,threads,capture,backend,isa,arm,rep,iters,ms,peak_bytes"
  lot65Small(seed,float32,extension=true)
  lot65Small(seed,float64,extension=true)
elif paramCount()==2 and paramStr(1)=="--lot67-lm":
  when defined(nimmlForwardProfile):
    quit("lot67-lm requires an uninstrumented binary",1)
  else:
    let seed=parseInt(paramStr(2))
    echo "phase,dtype,seed,threads,width,prefix,arm,rep,ms,peak_bytes"
    for width in [64,128,256,512]:
      benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormRows=true)
      benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormRows=true)
elif paramCount()==2 and paramStr(1)=="--lot67-profile":
  when defined(nimmlForwardProfile):
    let seed=parseInt(paramStr(2))
    var header="phase,dtype,seed,threads,width,prefix,arm,rep,elapsed_ns,peak_bytes"
    for phase in TypedForwardPhase:
      header.add("," & $phase & "_calls," & $phase & "_ns")
    for phase in TypedForwardPhase:
      if phase in TypedForwardAffinePhases:
        for field in ["native_calls","native_cells","scalar_cells","replayed_cells","tile_tasks"]:
          header.add("," & $phase & "_" & field)
        for isa in CpuIsa:header.add("," & $phase & "_" & $isa)
    echo header
    for width in [64,128,256,512]:
      benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormRows=true)
      benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormRows=true)
  else:
    quit("lot67-profile requires -d:nimmlForwardProfile",1)
elif paramCount()==2 and paramStr(1)=="--lot66-norm":
  let seed=parseInt(paramStr(2))
  echo "phase,dtype,seed,rows,width,threads,capture,backend,isa,arm,rep,iters,ms,peak_bytes"
  lot65Small(seed,float32,boundary=true)
  lot65Small(seed,float64,boundary=true)
  lot66Isa(seed,float32)
  lot66Isa(seed,float64)
  lot66Dispatch(seed)
elif paramCount()==2 and paramStr(1)=="--lot66-decode":
  let seed=parseInt(paramStr(2))
  echo "dtype,seed,threads,width,prefix,arm,rep,ms,peak_bytes"
  for width in [64,128,256,512]:
    benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormIsa=true)
    benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed,compareNormIsa=true)
elif paramCount()==2 and paramStr(1)=="--lot65-small":
  let seed=parseInt(paramStr(2))
  echo "phase,dtype,seed,rows,width,threads,capture,backend,isa,arm,rep,iters,ms,peak_bytes"
  lot65Small(seed,float32)
  lot65Small(seed,float64)
elif paramCount()==2 and paramStr(1)=="--lot65-decode":
  let seed=parseInt(paramStr(2))
  echo "dtype,seed,threads,width,prefix,arm,rep,ms,peak_bytes"
  for width in [64,256]:
    benchLanguage(float32,decodeSmall=true,decodeWidth=width,decodeSeed=seed)
    benchLanguage(float64,decodeSmall=true,decodeWidth=width,decodeSeed=seed)
elif paramCount()==1 and paramStr(1)=="--lot64-lm":
  echo "dtype,threads,d,hidden,context,layers,heads,kv_heads,vocab,mode,accurate_forward,rep,ms,loss,peak_bytes"
  benchLanguage(float32,normPrototype=true)
  benchLanguage(float64,normPrototype=true)
elif paramCount()==1 and paramStr(1)=="--lot64-norm":
  echo "dtype,rows,width,threads,capture,policy,rep,ms,peak_bytes"
  lot64Norm(float32)
  lot64Norm(float64)
elif paramCount()==2 and paramStr(1)=="--lot64-tuner":
  echo "dtype,seed,queries,keys,width,groups,threads,window,causal,policy,rep,ms,isa,schedule,layout,staging_bytes,phase,arms,completed,chosen,executed,rechecks,failures"
  let seed=parseInt(paramStr(2))
  lot64Tuner(seed,float32)
  lot64Tuner(seed,float64)
elif paramCount()==1 and paramStr(1)=="--lot63-forward":
  echo "dtype,threads,d,hidden,context,layers,heads,kv_heads,vocab,mode,accurate_forward,rep,ms,loss,peak_bytes"
  benchLanguage(float32,forwardPrototype=true)
  benchLanguage(float64,forwardPrototype=true)
elif paramCount()==1 and paramStr(1) in ["--lot63-f32","--lot63-f64","--lot63-f32-quick","--lot63-f64-quick"]:
  echo "dtype,threads,context,keys,head_width,kv_heads,window,causal,backend,arm,phase,rep,ms,schedule,layout,isa,staging_bytes,waves,query_ns,kv_ns,pwrites,tiles,empty_tiles,delta_native,compact,full_span,kv_pairs,kv_singles,skipped_keys,joint_phase,arms,completed,chosen,executed,challenger,rechecks,failures"
  if paramStr(1).startsWith("--lot63-f32"):lot63Bench(float32,paramStr(1).endsWith("-quick"))
  else:lot63Bench(float64,paramStr(1).endsWith("-quick"))
elif paramCount()==1 and paramStr(1) in ["--lot62-f32","--lot62-f64","--lot62-f32-quick","--lot62-f64-quick"]:
  echo "dtype,threads,context,keys,head_width,kv_heads,window,causal,backend,arm,phase,rep,ms,schedule,layout,isa,staging_bytes,waves,query_ns,kv_ns,pwrites,tiles,empty_tiles,delta_native,compact,full_span,kv_pairs,kv_singles,skipped_keys,joint_phase,arms,completed,chosen,executed,challenger,rechecks,failures"
  if paramStr(1).startsWith("--lot62-f32"):lot62Bench(float32,paramStr(1).endsWith("-quick"))
  else:lot62Bench(float64,paramStr(1).endsWith("-quick"))
elif paramCount()==1 and paramStr(1) in ["--lot61","--lot61-quick"]:
  echo "dtype,threads,context,keys,head_width,kv_heads,window,causal,backend,arm,phase,rep,ms,schedule,layout,isa,staging_bytes,waves,query_ns,kv_ns,pwrites,tiles,empty_tiles,delta_native,joint_phase,arms,completed,chosen,executed,challenger,rechecks,probe_completed,failures,sample_ns"
  lot61Bench(float32,paramStr(1)=="--lot61-quick")
  lot61Bench(float64,paramStr(1)=="--lot61-quick")
elif paramCount()==1 and paramStr(1) in ["--lot60","--lot60-quick"]:
  echo "dtype,threads,context,head_width,kv_heads,backend,arm,phase,rep,ms,schedule,layout,isa,staging_bytes,waves,query_ns,kv_ns,score_tail,dp_tail,score_scalar,dp_scalar,joint_phase,arms,completed,chosen,executed,challenger,stable,rechecks,probe_completed,failures,sample_ns,legacy_schedule_phase,legacy_schedule_completed,legacy_isa_phase,legacy_isa_completed"
  lot60Bench(float32,paramStr(1)=="--lot60-quick")
  lot60Bench(float64,paramStr(1)=="--lot60-quick")
elif paramCount()==1 and paramStr(1) in ["--lot59","--lot59-quick"]:
  echo "dtype,threads,context,head_width,kv_heads,backend,accumulation,arm,schedule,layout,isa,rep,ms,staging_bytes,waves,query_chunks,kv_chunks,query_ns,kv_ns,kv_pairs,kv_singles,score_keys,dp_keys,schedule_phase,schedule_completed,schedule_chosen,chosen_layout,arms,groups_pair0_ns,groups_pair1_ns,groups_pair2_ns,split_pair0_ns,split_pair1_ns,split_pair2_ns,pair_pair0_ns,pair_pair1_ns,pair_pair2_ns"
  lot59Bench(float32,paramStr(1)=="--lot59-quick")
  lot59Bench(float64,paramStr(1)=="--lot59-quick")
elif paramCount()==1 and paramStr(1) in ["--lot58","--lot58-quick"]:
  echo "dtype,threads,context,head_width,kv_heads,backend,accumulation,requested,schedule,isa,rep,ms,score_vector_keys,score_scalar_keys,chunks,query_chunks,kv_chunks,waves,staging_bytes,correction_bytes,delta_bytes,query_ns,kv_ns,kv_vector_keys,kv_scalar_keys,tuning_phase,tuning_completed,schedule_phase,schedule_completed,schedule_chosen,groups_pair0_ns,groups_pair1_ns,groups_pair2_ns,split_pair0_ns,split_pair1_ns,split_pair2_ns"
  if paramStr(1)=="--lot58":
    lot58Bench(float32)
    lot58Bench(float64)
  else:
    for t in [1,2,4,8]:
      lot58Pair(64,128,1,t,backendAuto,tgaCompensated,float32)
      lot58Pair(64,128,1,t,backendAuto,tgaCompensated,float64)
elif paramCount()==1 and paramStr(1)=="--lm57":
  echo "dtype,threads,d,hidden,tokens,layers,heads,kv_heads,vocab,policy,rep,ms,sum_loss,accounted_peak_bytes"
  benchLanguage(float32)
  benchLanguage(float64)
elif paramCount()==1 and paramStr(1) in ["--lot56","--lot57"]:
  echo "phase,dtype,threads,rows,inner,cols,kv_heads,backend,policy,isa,rep,ms,native_cells,scalar_cells,chunks,scratch_payload_bytes,tuning_phase,tuning_completed,tuning_avx2_ns,tuning_avx512_ns,avx2_pair0_ns,avx2_pair1_ns,avx2_pair2_ns,avx512_pair0_ns,avx512_pair1_ns,avx512_pair2_ns"
  lot56Bench(float32)
  lot56Bench(float64)
elif paramCount()==1 and paramStr(1)=="--backward":
  echo "phase,dtype,threads,context,head_width,heads,kv_heads,backend,policy,accumulation,isa,rep,ms,score_vector_keys,score_scalar_keys,score_replay_keys,dp_vector_keys,dp_scalar_keys,dp_replay_keys,update_vector_tiles,update_scalar_tiles,worker_chunks,correction_bytes,delta_bytes"
  backwardBench(float32)
  backwardBench(float64)
else:
  echo "phase,dtype,threads,context,head_width,heads,kv_heads,backend,policy,isa,rep,ms,score_vector_keys,score_scalar_keys,score_replay_keys,value_vector_tiles,value_scalar_tiles,worker_chunks,estimated_work,kv_bytes,context_peak_bytes"
  bench(float32)
  bench(float64)
