# Included after lot 71 to share its exact projection receipts and model.
# These six arms control attention only. There are no forced task counts.
const effects72=["prior","half","tail","width","current","repeat"]
proc configure72(arm:string) =
  doAssert arm in effects72
  let all=arm in ["current","repeat"]
  disableHalf72=not (all or arm=="half")
  disableTail72=not (all or arm=="tail")
  disableWidths72=not (all or arm=="width")

proc pages72[F:SomeFloat](mode:string;seed:int;_:typedesc[F]) =
  const dtype=when F is float64:"f64" else:"f32"
  const half=32 div sizeof(F)
  const heads=4
  const iters=4
  var cases:seq[(int,int,int)] # head width, page size, visible keys
  case mode
  of "half":cases= @[(64,half,96),(128,half,96),(128,3*half,96),(128,2*half,96)]
  of "tail":cases= @[(64,1,25),(128,3,33),(128,7,63),(128,15,93),(128,64,127),(64,64,64)]
  of "width":
    for w in [15,16,28,30,32,34,48,64,96,128,192,256,257]:cases.add((w,16,96))
  of "current":cases= @[(28,8,97),(30,8,97),(32,8,97),(34,8,97),(128,8,97),
                         (128,16,97),(192,16,97),(128,64,513)]
  else:raise newException(ValueError,"unknown effect")
  for be in pairedBackends():
    let ctx=newExecutionContext(threads=2,backend=be)
    withContext(ctx):
      for (d,size,n) in cases:
        let q=patterned([1,heads,1,d],seed,F)
        let cache=newTypedKvCache(1,2,d,d,n,F,pageSize=size)
        cache.appendKv(patterned([1,2,n,d],seed+1,F),patterned([1,2,n,d],seed+2,F))
        let original=cache.kvStats
        let expected=typedAttentionCached(q,cache,typedAttentionConfig(true,kernel=takScalar))
        let cfg=typedAttentionConfig(causal=true)
        var runs=newJArray()
        var reference:TypedAttentionStats
        configure72("prior")
        discard typedAttentionCached(q,cache,cfg)
        reference=lastTypedAttentionStats()
        for rep in -2..<10:
          for pos in 0..1:
            let arm=if (seed+rep+pos+2) mod 2==0:"prior" else:mode
            configure72(arm)
            var y:TensorOf[F]
            resetTensorAllocationCount()
            let tick=getMonoTime()
            for i in 0..<iters:y=typedAttentionCached(q,cache,cfg)
            let ns=(getMonoTime()-tick).inNanoseconds
            let st=lastTypedAttentionStats()
            let allocs=tensorAllocationCount()
            doAssert allocs==iters and cache.kvStats==original and ns>0
            exactNormBits(y,expected)
            doAssert st.scoreVectorKeys+st.scoreScalarKeys==heads*n and st.scoreReplayKeys==0
            doAssert st.workerChunks==reference.workerChunks and st.estimatedWork==reference.estimatedWork
            doAssert st.valueVectorTiles==reference.valueVectorTiles
            if rep>=0:
              runs.add(%*{"rep":rep,"pos":pos,"arm":arm,"ns":ns,"allocs":allocs,
                "vector":st.scoreVectorKeys,"half":st.scoreHalfKeys,"tail":st.scoreTailKeys,
                "scalar":st.scoreScalarKeys,"workers":st.workerChunks,"work":st.estimatedWork})
        echo $(%*{"mode":mode,"seed":seed,"dtype":dtype,"backend": $be,
          "isa":ord(ctx.isa),"width":d,"page":size,"keys":n,"iters":iters,"runs":runs})
    ctx.shutdown()
  configure72("current")

proc model72[F:SomeFloat](model:TypedLanguageModel[F];seed,d:int;input:seq[int]) =
  # A separate process for each training policy and restart. Warm arms
  # share the actual selected ISA, trials, projections and pool.
  const dtype=when F is float64:"f64" else:"f32"
  const prefix=32
  let product=paramStr(5)
  let pre=parseInt(paramStr(6))
  let be=parseEnum[BackendKind](paramStr(7))
  let size=parseInt(paramStr(8))
  let restart=parseInt(paramStr(9))
  let train=paramStr(10)
  let quick=paramStr(11) in ["smoke","vote-smoke"]
  let vote=paramStr(11) in ["vote","vote-smoke"]
  # Never change an ISA rule once this fresh process starts measuring.
  # vote runs always use the new attention paths on both sides.
  previousVote72=train=="prior"
  let tokens=if quick:24 else:96
  let reps=if vote:1 elif quick:2 else:4
  let dec=if d<256:1 else:2
  doAssert train in ["prior","current"] and paramStr(11) in ["smoke","full","vote","vote-smoke"]
  doAssert be in pairedBackends() and pre in [1,2,8] and pre>=dec
  doAssert size in [8,16] and restart in 0..2
  let ctx=newExecutionContext(threads=pre,backend=be,memoryLimit=192*1024*1024)
  var refs:array[96,TensorOf[F]]
  var attention:array[96,TypedAttentionStats]
  var settled:Pattern71
  var refPrefill:TensorOf[F]
  var expectedAllocs:int
  var runs=newJArray()
  withContext(ctx):
    for rep in -1..<reps:
      for pos in 0..<(if rep<0 or vote:1 else:effects72.len):
        let order=if rep mod 2==0:pos else:effects72.high-pos
        let arm=if vote:"current" elif rep<0:train else:effects72[(seed+restart+order+rep div 2) mod effects72.len]
        configure72(arm)
        let session=newTypedGenerationSession(model,prefix+tokens,pageSize=size,
          prefillThreads=pre,decodeThreads=dec)
        let pf=session.appendTypedTokens(input.toOpenArray(0,prefix-1))
        if rep<0:refPrefill=pf
        else:exactNormBits(pf,refPrefill)
        resetTensorAllocationCount()
        var ns:array[96,int64]
        var chunks,vector,half,tail:int
        for i in 0..<tokens:
          projectionCount71=0
          let tick=getMonoTime()
          let logits=session.appendTypedTokens([input[prefix+i]])
          ns[i]=(getMonoTime()-tick).inNanoseconds
          doAssert ns[i]>0 and projectionCount71==13
          let st=lastTypedAttentionStats()
          doAssert st.scoreVectorKeys+st.scoreScalarKeys==4*(prefix+i+1) and st.scoreReplayKeys==0
          doAssert st.workerChunks in 1..dec
          chunks+=st.workerChunks
          vector+=st.scoreVectorKeys
          half+=st.scoreHalfKeys
          tail+=st.scoreTailKeys
          if rep<0:
            refs[i]=logits
            attention[i]=st
            if i>=20:doAssert probes71==settled
            settled=probes71
          else:
            exactNormBits(logits,refs[i])
            doAssert probes71==settled
            doAssert st.estimatedWork==attention[i].estimatedWork and
              st.workerChunks==attention[i].workerChunks
        let allocs=tensorAllocationCount()
        if rep<0:expectedAllocs=allocs
        doAssert allocs==expectedAllocs and session.sessionStats.tokens==prefix+tokens
        runs.add(%*{"rep":rep,"pos":pos,"arm":arm,"ns":ns[0..<tokens],"allocs":allocs,
          "projection":receipt71(settled),"chunks":chunks,"vector":vector,"half":half,"tail":tail})
  ctx.shutdown()
  configure72("current")
  var trials=newJArray()
  for evidence in isaEvidence72:
    if evidence.phase==otpSettled:
      trials.add(%*[evidence.avx2SamplesNs,evidence.avx512SamplesNs])
    else:
      doAssert evidence.phase==otpBypass
      trials.add(newJArray())
  echo $(%*{"seed":seed,"d":d,"dtype":dtype,"product":product,"pre":pre,"dec":dec,
    "backend": $be,"isa":ord(ctx.isa),"page":size,"restart":restart,"train":train,
    "tokens":tokens,"vote":vote,"isa_trials":trials,"runs":runs})
