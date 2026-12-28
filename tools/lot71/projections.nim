# Included only by the lot 71 driver. Each process owns one pool, model,
# ISA decision and cold trace. Repeated samples never retrain the selector.
import std/json

proc checkWake71() =
  # Each submission owns all output indices exactly once, including
  # sparse changes in active worker count, failure and restart.
  let pool=newThreadPool(7)
  var marks:array[23,int]
  let dest=addr marks
  proc visit(lo,hi:int) {.gcsafe.} =
    doAssert insidePoolJob() and parallelCapacity()==1
    for i in lo..<hi:inc dest[][i]
  for i in 0..<128:
    unlockBeforeWake71=(i mod 4) in [1,2]
    withThreadBudget(1+(i mod 7)):
      pool.parallelForChunks(marks.len,visit)
    for n in marks:doAssert n==i+1
    if i mod 31==0:pool.shutdown()
  for unlock in [false,true]:
    unlockBeforeWake71=unlock
    var caught=false
    try:
      pool.parallelForChunks(2,proc(lo,hi:int) {.gcsafe.} =
        if lo!=0:raise newException(ValueError,"wake test"))
    except WorkerJobError:caught=true
    doAssert caught
    pool.parallelForChunks(marks.len,visit)
    pool.shutdown()
  for n in marks:doAssert n==130
  unlockBeforeWake71=false

proc pool71(seed:int) =
  # Measure arrival and synchronous return separately. Each participant
  # writes a different cache line. No printing or allocation in the job.
  checkWake71()
  for threads in budgets69(seed):
    let ctx=newExecutionContext(threads=threads)
    withContext(ctx):
      var stamps:array[8,array[16,int64]]
      let dest=addr stamps
      proc mark(lo,hi:int) {.gcsafe.} =
        doAssert hi==lo+1
        dest[][lo][0]=getMonoTime().ticks
      var runs=newJArray()
      for rep in -4..<64:
        for pos in 0..1:
          unlockBeforeWake71=(seed+rep+pos+4) mod 2==1
          let start=getMonoTime().ticks
          if threads==1:mark(0,1)
          else:parallelForChunks(threads,mark)
          let finish=getMonoTime().ticks
          var entries:seq[int64]
          for j in 0..<threads:
            doAssert stamps[j][0] in start..finish
            entries.add(stamps[j][0]-start)
          if rep>=0:
            runs.add(%*{"rep":rep,"pos":pos,"unlock":unlockBeforeWake71,
              "ns":finish-start,"arrival":entries})
      echo $(%*{"seed":seed,"threads":threads,"runs":runs})
    ctx.shutdown()
  unlockBeforeWake71=false

proc tail71[F:SomeFloat](seed:int;_:typedesc[F]) =
  # Only the group size in the final complete vectors changes. Include
  # unaffected widths and AVX2 as controls, including the fixed K/V path.
  const dtype=when F is float64:"f64" else:"f32"
  for be in pairedBackends():
    let ctx=newExecutionContext(threads=1,backend=be)
    withContext(ctx):
      for (k,n) in [(48,18),(48,22),(48,24),(48,31),(48,32),(48,48),
                    (112,56),(120,60),(128,63),(128,64),(136,68),(88,120)]:
        let x=patterned([1,k],seed,F)
        let w=patterned([k,n],seed+3,F)
        let expected=matmulProductAccurate(x,w,tgvLegacy)
        var runs=newJArray()
        const iters=64
        for rep in -2..<12:
          for position in 0..1:
            let old=(rep+position+seed+2) mod 2==0
            singleVectorTail71=old
            var y:TensorOf[F]
            resetTensorAllocationCount()
            let start=getMonoTime()
            for step in 0..<iters:y=matmulProductAccurate(x,w,tgvAdaptive)
            let ns=(getMonoTime()-start).inNanoseconds
            let s=lastTypedContractionStats()
            doAssert tensorAllocationCount()==iters and s.replayedCells==0
            exactNormBits(y,expected)
            if rep>=0:
              runs.add(%*{"rep":rep,"pos":position,"old":old,"ns":ns,
                "isa":ord(s.isa),"small":s.smallCells,"kv64":s.kv64Cells})
        echo $(%*{"seed":seed,"dtype":dtype,"backend": $be,"k":k,"n":n,
          "iters":iters,"runs":runs})
    ctx.shutdown()
  singleVectorTail71=false

type
  Pattern71=array[13,Projection71]
  Trial71=object
    tasks:int
    ns:int64
  Trace71=array[4,seq[Trial71]]

proc key71(j:int):int =
  # Q and O share one exact key. K and V share another. Both transformer
  # blocks contribute to those votes, in actual call order.
  case j mod 6
  of 0,3:0
  of 1,2:1
  of 4:2
  else:3

proc prior70(trace:seq[Trial71]):int =
  # Replay the lot 70 incumbent on precisely the same round trips.
  doAssert trace.len==14
  var paired:array[2,array[6,int64]]
  for i in 2..<14:paired[trace[i].tasks-1][i div 2-1]=trace[i].ns
  if sustainedTaskGain(paired[0],paired[1]):1 else:2

proc selectors71(mode:string):seq[string] =
  case mode
  of "native": @["current","prior","q1","q2","out1","out2","up1","up2","down1","down2"]
  of "kv": @["current","prior","kv1","kv2"]
  else: @["current","prior","withoutSmall","repeat"]

proc configure71(arm:string; settled:Pattern71; trace:Trace71) =
  forceTasks71=default(array[13,int])
  disableSmall71=arm=="withoutSmall"
  singleVectorTail71=arm=="prior"
  for j in 0..<12:
    let p=settled[j]
    if p.phase!=otpSettled:continue
    let site=["q","kv","kv","out","up","down"][j mod 6]
    if arm=="prior" and p.initial==1:
      forceTasks71[j]=prior70(trace[key71(j)])
    elif arm==site & "1":forceTasks71[j]=1
    elif arm==site & "2":forceTasks71[j]=2

proc receipt71(pattern:Pattern71):JsonNode =
  result=newJArray()
  for p in pattern:
    doAssert p.phase in {otpBypass,otpSettled} and p.isaPhase in {otpBypass,otpSettled}
    result.add(%*[p.k,p.n,ord(p.isa),p.tasks,p.initial,p.small,p.kv64])

proc benchSessions71[F:SomeFloat](model:TypedLanguageModel[F];seed,d:int;input:seq[int]) =
  const dtype=when F is float64:"f64" else:"f32"
  let mode=paramStr(2)
  let pre=parseInt(paramStr(6))
  let be=parseEnum[BackendKind](paramStr(7))
  let restart=parseInt(paramStr(8))
  let quick=paramStr(9)=="smoke"
  let tokens=if quick:24 else:96
  let reps=if quick:2 else:6
  let dec=if mode=="small":1 else:2
  const prefix=32
  doAssert paramStr(9) in ["smoke","full"] and be in pairedBackends()
  doAssert (if mode=="small":pre==1 else:pre in [2,8])
  let ctx=newExecutionContext(threads=pre,backend=be,memoryLimit=128*1024*1024)
  let arms=selectors71(mode)
  var refPrefill:TensorOf[F]
  var refs:array[96,TensorOf[F]]
  var settled:Pattern71
  var trace:Trace71
  var runs=newJArray()
  withContext(ctx):
    for rep in -1..<reps:
      for pos in 0..<(if rep<0:1 else:arms.len):
        # Mirror each rotation. Every variant occupies both early and late
        # positions, including when there are more variants than repetitions.
        let order=if rep mod 2==0:pos else:arms.high-pos
        let arm=if rep<0:"train" else:arms[(order+seed+restart+rep div 2) mod arms.len]
        configure71(arm,settled,trace)
        let session=newTypedGenerationSession(model,prefix+tokens,pageSize=8,
          prefillThreads=pre,decodeThreads=dec)
        resetTensorAllocationCount()
        let start=getMonoTime()
        let pf=session.appendTypedTokens(input[0..<prefix])
        let preNs=(getMonoTime()-start).inNanoseconds
        let preAllocs=tensorAllocationCount()
        if rep<0:refPrefill=pf
        else:exactNormBits(pf,refPrefill)
        resetTensorAllocationCount()
        var first,early,tail:int64
        var last:Pattern71
        for i in 0..<tokens:
          projectionCount71=0
          let tick=getMonoTime()
          let logits=session.appendTypedTokens([input[prefix+i]])
          let ns=(getMonoTime()-tick).inNanoseconds
          if i==0:first=ns
          if i<24:early+=ns
          else:tail+=ns
          doAssert projectionCount71==13
          if rep<0:
            refs[i]=logits
            for j in 0..<12:
              let p=probes71[j]
              if p.phase in {otpWarmup,otpSample}:
                doAssert p.trialNs>0
                trace[key71(j)].add(Trial71(tasks:p.tasks,ns:p.trialNs))
          else:exactNormBits(logits,refs[i])
          if i>0 and (rep>=0 or i>=20):doAssert probes71==last
          last=probes71
        let allocs=tensorAllocationCount()
        doAssert session.sessionStats.tokens==prefix+tokens
        if rep<0:settled=last
        runs.add(%*{"arm":arm,"rep":rep,"pos":pos,"prefill":preNs,"first":first,
          "early":early,"tail":tail,"allocs":[preAllocs,allocs],"projection":receipt71(last)})
  ctx.shutdown()
  echo $(%*{"mode":mode,"seed":seed,"dtype":dtype,"d":d,"pre":pre,"dec":dec,
    "backend": $be,"restart":restart,"tokens":tokens,"trials":trace,"runs":runs})
