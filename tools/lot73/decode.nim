# Each launch owns the real pool, ISA vote and task cache. Change one
# incumbent at a time, before the first call. Never force a warm decision.
proc model73[F:SomeFloat](model:TypedLanguageModel[F];seed,d:int;input:seq[int]) =
  const dtype=when F is float64:"f64" else:"f32"
  const prefix=32
  let product=paramStr(5)
  let pre=parseInt(paramStr(6))
  let be=parseEnum[BackendKind](paramStr(7))
  let page=parseInt(paramStr(8))
  let start=parseInt(paramStr(9))
  let train=paramStr(10)
  let quick=paramStr(11)=="smoke"
  let tokens=if quick:24 else:96
  let dec=if d<256:1 else:2
  doAssert paramStr(11) in ["smoke","full"]
  doAssert be in pairedBackends() and pre in [1,2,8] and pre>=dec
  doAssert page in [8,16,64] and start in 0..2
  when defined(nimmlLot74Bench):
    doAssert train in ["prior74","current74"]
    priorTaskVote74=train=="prior74"
  else:
    doAssert train in ["prior","up","down","current"]
    skipUp73=train in ["prior","down"]
    skipDown73=train in ["prior","up"]
  let ctx=newExecutionContext(threads=pre,backend=be,memoryLimit=192*1024*1024)
  var refs:array[97,TensorOf[F]]
  var attention:array[96,TypedAttentionStats]
  var trace:Trace71
  var settled:Pattern71
  var runs=newJArray()
  withContext(ctx):
    for rep in 0..(if quick:1 else:3):
      let session=newTypedGenerationSession(model,prefix+tokens,pageSize=page,
        prefillThreads=pre,decodeThreads=dec)
      let tick=getMonoTime()
      let pf=session.appendTypedTokens(input.toOpenArray(0,prefix-1))
      let preNs=(getMonoTime()-tick).inNanoseconds
      if rep==0:refs[0]=pf
      else:exactNormBits(pf,refs[0])
      resetTensorAllocationCount()
      var ns:array[96,int64]
      var chunks:array[96,int]
      for i in 0..<tokens:
        projectionCount71=0
        let now=getMonoTime()
        let logits=session.appendTypedTokens([input[prefix+i]])
        ns[i]=(getMonoTime()-now).inNanoseconds
        doAssert projectionCount71==13 and ns[i]>0
        let st=lastTypedAttentionStats()
        doAssert st.scoreVectorKeys+st.scoreScalarKeys==4*(prefix+i+1) and st.scoreReplayKeys==0
        chunks[i]=st.workerChunks
        if rep==0:
          refs[1+i]=logits
          attention[i]=st
          for j in 0..<12:
            let p=probes71[j]
            if p.phase in {otpWarmup,otpSample}:
              trace[key71(j)].add(Trial71(tasks:p.tasks,ns:p.trialNs))
          if i>=20:doAssert probes71==settled
          settled=probes71
        else:
          exactNormBits(logits,refs[1+i])
          doAssert probes71==settled
          doAssert st.workerChunks==attention[i].workerChunks and
            st.estimatedWork==attention[i].estimatedWork
      doAssert session.sessionStats.tokens==prefix+tokens
      runs.add(%*{"rep":rep,"ns":ns[0..<tokens],"prefill":preNs,"chunks":chunks[0..<tokens],
        "allocs":tensorAllocationCount(),"projection":receipt71(probes71)})
  ctx.shutdown()
  var trials=newJArray()
  for evidence in isaEvidence72:
    if evidence.phase==otpSettled:
      trials.add(%*[evidence.avx2SamplesNs,evidence.avx512SamplesNs])
    else:
      doAssert evidence.phase==otpBypass
      trials.add(newJArray())
  # The controller also compares all output bytes across fresh processes.
  var bytes=newString(128*(tokens+1)*sizeof(F))
  for i in 0..tokens:
    doAssert refs[i].numel==128 and refs[i].isContiguous
    copyMem(addr bytes[i*128*sizeof(F)],refs[i].basePtr,128*sizeof(F))
  writeFile(paramStr(12),bytes)
  echo $(%*{"seed":seed,"d":d,"dtype":dtype,"product":product,"pre":pre,"dec":dec,
    "backend": $be,"isa":ord(ctx.isa),"page":page,"restart":start,"train":train,
    "tokens":tokens,"isa_trials":trials,"tasks":trace,"runs":runs})
