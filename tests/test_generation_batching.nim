## Batched generation: real projection batches, independent KV and RNG,
## ragged cursors, transaction failure semantics and low-level logits parity.
import std/[json, math]
import nimml

template rejects(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

proc near(a,b: Tensor; rtol = 3e-5) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    let x = float64(a.basePtr[i]); let y = float64(b.basePtr[i])
    doAssert abs(x-y) <= rtol*(1.0+max(abs(x),abs(y))),
      "logits mismatch at " & $i & ": " & $x & " vs " & $y

proc compareRows(batch: Tensor; rows: openArray[Tensor]) =
  doAssert batch.shape[0] == rows.len
  for i,row in rows: near(batch.slice(0,i,i+1),row)

proc makeModel(bits=32; pos=pkNone; online=false; postNorm=false;
               moe=false; tied=false; width=32; ropeHalf=false): LanguageModelLayer =
  var cfg = transformerConfig(width,4,width*2,true)
  cfg.kvHeads = 2
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.preNorm = not postNorm
  cfg.window = 17
  cfg.slopes = @[0.01,0.02,0.04,0.08]
  cfg.rope = ropeConfig(10000.0,scaling=rsLinear,scale=2.0,
    layout=if ropeHalf: rlRotateHalf else: rlAdjacent)
  if moe: enableMoe(cfg,4,2)
  result = languageModel(64,160,2,cfg,pos,tieEmbeddings=tied)
  result.training = false
  if online:
    for b in result.backbone.blocks: setAttentionKernel(b.attn,akOnline,7)
  if bits != 32: freezeForInference(result,bits)

proc prefix(n,offset: int): seq[int] =
  for i in 0..<n: result.add((i*7+offset) mod 63+1)

proc cacheParity(m: LanguageModelLayer) =
  # First prefill same length into independently allocated cache histories.
  let a = newLanguageCache(m,1,145)
  let b = newLanguageCache(m,1,140)
  let ra = newLanguageCache(m,1,145)
  let rb = newLanguageCache(m,1,140)
  let x = @[prefix(20,1),prefix(20,17)]
  compareRows(m.cachedPrefillBatch(tokenIdsBatched(x),[a,b]),
    [m.cachedPrefill(tokenIds(x[0]),ra),m.cachedPrefill(tokenIds(x[1]),rb)])
  # Then deliberately desynchronize positions, with offsets in RoPE/position.
  let extra = prefix(81,11)
  near(m.cachedPrefill(tokenIds(extra),a),m.cachedPrefill(tokenIds(extra),ra))
  let p = @[prefix(7,9),prefix(7,27)]
  compareRows(m.cachedPrefillBatch(tokenIdsBatched(p),[a,b]),
    [m.cachedPrefill(tokenIds(p[0]),ra),m.cachedPrefill(tokenIds(p[1]),rb)])
  for i in 0..<3:
    compareRows(m.cachedStepBatch(tokenIds([2,1],[i+3,i+15]),[b,a]),
      [m.cachedStep(tokenIds([i+3]),rb),m.cachedStep(tokenIds([i+15]),ra)])
  doAssert a.used == ra.used and b.used == rb.used
  let used = a.used
  rejects: discard m.cachedStepBatch(tokenIds([2,1],[1,2]),[a,a])
  rejects: discard m.cachedStepBatch(tokenIds([2,1],[1,64]),[a,b])
  rejects: discard m.cachedStepBatch(tokenIds([2,2],[1,2,3,4]),[a,b])
  doAssert a.used == used
  compareRows(m.cachedStepBatch(tokenIds([2,1],[3,4]),[a,b]),
    [m.cachedStep(tokenIds([3]),ra),m.cachedStep(tokenIds([4]),rb)])
  # Paged variant: distinct page sizes, wrap and non-ring on the same batch,
  # including the historical >64-score fallback. No dense materialization.
  let c = newPagedLanguageCache(m,1,11,4,ring=true)
  let d = newPagedLanguageCache(m,1,140,65)
  let e = newPagedLanguageCache(m,1,17,7,ring=true)
  let rc = newPagedLanguageCache(m,1,11,4,ring=true)
  let rd = newPagedLanguageCache(m,1,140,65)
  let re = newPagedLanguageCache(m,1,17,7,ring=true)
  let initC = prefix(10,4); let initD = prefix(83,7); let initE = prefix(15,9)
  near(m.cachedPrefill(tokenIds(initC),c),m.cachedPrefill(tokenIds(initC),rc))
  near(m.cachedPrefill(tokenIds(initD),d),m.cachedPrefill(tokenIds(initD),rd))
  near(m.cachedPrefill(tokenIds(initE),e),m.cachedPrefill(tokenIds(initE),re))
  let p2 = @[prefix(3,10),prefix(3,22),prefix(3,31)]
  compareRows(m.cachedPrefillBatch(tokenIdsBatched(p2),[c,d,e]),
    [m.cachedPrefill(tokenIds(p2[0]),rc),m.cachedPrefill(tokenIds(p2[1]),rd),
     m.cachedPrefill(tokenIds(p2[2]),re)])
  for i in 0..<8:
    compareRows(m.cachedStepBatch(tokenIds([3,1],[i+1,i+15,i+25]),[e,d,c]),
      [m.cachedStep(tokenIds([i+1]),re),m.cachedStep(tokenIds([i+15]),rd),
       m.cachedStep(tokenIds([i+25]),rc)])
  doAssert c.used == 11 and e.used == 17 and d.used == rd.used
  for x in [c,d,e]: doAssert pagedLanguageMaterializeCalls(x) == 0
  # Foreign cache and stale cache rejection before any write.
  let other = makeModel()
  let bad = newPagedLanguageCache(other,1,16,4)
  let usedD = d.used
  rejects: discard m.cachedStepBatch(tokenIds([2,1],[1,2]),[d,bad])
  doAssert d.used == usedD and bad.used == 0
  compareRows(m.cachedStepBatch(tokenIds([2,1],[8,9]),[d,c]),
    [m.cachedStep(tokenIds([8]),rd),m.cachedStep(tokenIds([9]),rc)])

proc sessionParity(m: LanguageModelLayer) =
  let cfg = samplingConfig(temperature=0.8,topK=8,topP=0.9,
                           repetitionPenalty=1.1,typicalP=0.95)
  let requests = @[
    generationRequest([1,2,3],18,cfg,defaultCachePolicy(),seed=13),
    generationRequest([5,6,7],8,cfg,defaultCachePolicy(),seed=17),
    generationRequest([7,3,2,1],14,cfg,pagedCachePolicy(3),seed=22),
    generationRequest([6,3,5,7],17,cfg,pagedCachePolicy(5,ring=true),seed=31),
    generationRequest([1,1,4,2],4,cfg,pagedCachePolicy(2),seed=55),
    generationRequest([9,8,7],16,cfg,autoCachePolicy(pagedMinCapacity=1,pageSize=5),seed=61),
    generationRequest([8,1,3],4,cfg,defaultCachePolicy(),seed=72)]
  var refs: seq[GenerationSession]
  for r in requests:
    refs.add(newGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,r.eos,r.seed))
  let actual = newGenerationSessions(m,requests,maxBatchSize=3)
  # One deterministically chosen EOS and one full-at-construction session.
  let expectedEos = refs[0].fork().step()
  refs[0].eos = expectedEos; actual[0].eos = expectedEos
  for i in 0..<actual.len:
    doAssert actual[i].tokens == refs[i].tokens and actual[i].finished == refs[i].finished
  # Reorder active membership between rounds (no persistent scheduler state).
  for round in 0..<3:
    let ids = stepBatch(actual,maxBatchSize=2)
    for i,id in ids: doAssert id == refs[i].step()
    doAssert actual[0].finished and actual[4].finished and actual[6].finished
  let outp = generateBatchN([actual[5],actual[3],actual[2],actual[1]],4,maxBatchSize=3)
  for j,i in [5,3,2,1]: doAssert outp[j] == refs[i].generateN(4)
  var streamed = newSeq[seq[int]](actual.len)
  streamBatch(actual,2,proc(row,tok,index:int) =
    doAssert index == streamed[row].len
    streamed[row].add(tok))
  for i,s in actual:
    doAssert streamed[i] == refs[i].generateN(2)
    doAssert s.tokens == refs[i].tokens
    doAssert rngToJson(s.rng) == rngToJson(refs[i].rng)
    doAssert s.kvStorageBytes == refs[i].kvStorageBytes
    doAssert s.materializeCalls == 0
    doAssert s.finished == refs[i].finished

type ObservedHead = ref object of Layer
  delegate: Layer
  calls: seq[tuple[bsz,t,budget:int]]
  fail: bool

method forward(h: ObservedHead; x: Tensor): Tensor =
  h.calls.add((x.shape[0],x.shape[1],parallelCapacity()))
  if h.fail: raise newException(ValueError,"injected head exception")
  forward(h.delegate,x)

proc observe(m: LanguageModelLayer): ObservedHead =
  result = ObservedHead(delegate: m.head)
  m.loraHead = result

let budget = min(cpuProfileBudget(),4)
let ctx = newExecutionContext(threads=budget,backend=backendScalar,deterministic=true)
withContext(ctx):
  setGlobalSeed(1337)
  for bits in [32,4,8]:
    let m = makeModel(bits=bits,pos=pkLearned,ropeHalf=bits==4)
    cacheParity(m)
    sessionParity(m)
    echo "✔ F32/INT4/INT8 logits, session/RNG and page isolation bits=",bits
  for m in [makeModel(pos=pkSinusoidal,online=true,postNorm=true),
            makeModel(pos=pkNone,moe=true,tied=true),
            makeModel(pos=pkLearned,tied=true,width=64)]:
    cacheParity(m)
    sessionParity(m)
  echo "✔ online, post-norm, sinusoidal, MoE, tied head and wider worker tasks"

  block actualBatchAndProfiles:
    let m = makeModel()
    let h = observe(m)
    let p1 = CpuThreadProfile(recommendedThreads: 1,isa: isaScalar,deterministic:true)
    let pN = CpuThreadProfile(recommendedThreads: budget,isa: isaScalar,deterministic:true)
    let pair = generationThreadProfiles(pN,p1)
    let r1 = newRng(42)
    let r2 = newRng(43)
    let cfg = samplingConfig(temperature=0.8,topK=8)
    let reqs = [
      generationRequest([1,2],14,cfg,rng=r1,profiles=pair),
      generationRequest([3,4],15,cfg,rng=r2,profiles=pair),
      generationRequest([5,6,7],16,cfg,profiles=pair),
      generationRequest([3,9],17,cfg,profiles=pair)]
    m.training = true
    let s = newGenerationSessions(m,reqs,maxBatchSize=2)
    doAssert h.calls == @[(2,2,budget),(1,2,budget),(1,3,budget)]
    doAssert m.training and s[0].rng == r1 and s[1].rng == r2
    h.calls.setLen(0)
    discard stepBatch(s,maxBatchSize=3)
    doAssert h.calls == @[(3,1,1),(1,1,1)]
    doAssert m.training and parallelCapacity() == budget and threadBudgetLimit() == 0
    h.calls.setLen(0)
    streamBatch(s,1,proc(row,tok,index:int) =
      doAssert parallelCapacity() == budget and threadBudgetLimit() == 0)
    doAssert h.calls == @[(4,1,1)]
    # Different decode caps must never be merged. Model and cache kind also
    # split; an unprofiled session stays under the caller's policy.
    s[2].setGenerationThreadProfiles()
    h.calls.setLen(0)
    discard stepBatch(s)
    doAssert h.calls == @[(3,1,1),(1,1,budget)]
    if budget > 1:
      let blocked = newGenerationSession(m,[1,2],9,cfg,profiles=generationThreadProfiles(p1,pN))
      let before = blocked.tokens
      let rngBefore = rngToJson(blocked.rng)
      withThreadBudget(1):
        rejects: discard stepBatch([s[0],blocked])
      doAssert blocked.tokens == before and rngToJson(blocked.rng) == rngBefore
    let old = s[0].tokens
    let oldRng = rngToJson(s[0].rng)
    rejects: discard stepBatch([s[0],s[0]])
    rejects: discard stepBatch([s[0],nil])
    rejects: discard stepBatch(s,maxBatchSize=0)
    let aliased = newGenerationSession(m,[1,2],12,cfg,rng=r1)
    rejects: discard stepBatch([s[0],aliased])
    rejects: discard newGenerationSessions(m,[reqs[0],reqs[0]])
    doAssert s[0].tokens == old and rngToJson(s[0].rng) == oldRng
    doAssert newGenerationSessions(m,[]).len == 0
    doAssert stepBatch([]).len == 0
    doAssert generateBatchN(s,0).len == s.len
    echo "✔ observed true batch sizes, maxBatchSize, budgets, callback and alias rejection"

  block calibration:
    let cfg = samplingConfig(temperature=0)
    let reqs = [generationRequest([1,2],10,cfg),generationRequest([3,4],11,cfg)]
    let factory = proc(): LanguageModelLayer = makeModel()
    let pf = profileCpuThreads(generationBatchCpuProbeFactory(factory,reqs),[1],
      poolThreads=budget,backend=backendScalar,warmup=1,repetitions=1,rounds=1)
    let df = profileCpuThreads(generationBatchCpuProbeFactory(factory,reqs,decodeTokens=2),[1],
      poolThreads=budget,backend=backendScalar,warmup=1,repetitions=1,rounds=1)
    var tuned = reqs
    for r in tuned.mitems: r.profiles = generationThreadProfiles(pf,df)
    let sessions = newGenerationSessions(makeModel(),tuned)
    doAssert sessions[0].generationThreadBudgets == (1,1)
    doAssert generateBatchN(sessions,2)[0].len == 2
    rejects:
      discard generationBatchCpuProbeFactory(factory,tuned)
    rejects:
      discard generationBatchCpuProbeFactory(factory,reqs,decodeTokens=8)
    echo "✔ actual batch calibration and adoption"

  block failureIsolation:
    let a = makeModel(); let b = makeModel(); let c = makeModel()
    let h = observe(b)
    let cfg = samplingConfig(temperature=0.8,topK=8)
    let s1 = newGenerationSession(a,[1,2,3],12,cfg)
    let s2 = newGenerationSession(b,[3,4,5],12,cfg,pagedCachePolicy(4),seed=5)
    let s3 = newGenerationSession(b,[6,7],13,cfg,pagedCachePolicy(5),seed=7)
    let s4 = newGenerationSession(c,[4,5,6],12,cfg)
    b.training = true
    let t2 = s2.tokens; let t3 = s3.tokens; let t4 = s4.tokens
    let r2 = rngToJson(s2.rng); let r3 = rngToJson(s3.rng); let r4 = rngToJson(s4.rng)
    let initialCalls = h.calls.len
    h.fail = true
    rejects: discard stepBatch([s1,s2,s3,s4])
    doAssert s1.tokens.len == 4 # previous model group committed
    doAssert s2.tokens == t2 and s3.tokens == t3 and s4.tokens == t4
    doAssert rngToJson(s2.rng) == r2 and rngToJson(s3.rng) == r3 and rngToJson(s4.rng) == r4
    doAssert h.calls.len == initialCalls+1 and h.calls[^1].bsz == 2
    doAssert b.training and parallelCapacity() == budget and threadBudgetLimit() == 0
    h.fail = false
    rejects: discard s2.step() # no sampling through a poisoned session cache
    rejects: discard stepBatch([s3,s4]) # preflight before any write
    doAssert s2.tokens == t2 and rngToJson(s2.rng) == r2
    doAssert s4.tokens == t4 and rngToJson(s4.rng) == r4
    s2.reset(); s3.truncate(s3.promptLen)
    doAssert stepBatch([s2,s3,s4]).len == 3
    echo "✔ microbatch failure: RNG/tokens staged, poison detection, recovery and unaffected groups"

  block staleAndMemory:
    let m = makeModel()
    let x = newGenerationSession(m,[1,2],10,samplingConfig())
    let y = newGenerationSession(m,[3,4],10,samplingConfig())
    let old = x.tokens; let oldRng = rngToJson(x.rng)
    inc m.revision
    rejects: discard stepBatch([x,y])
    doAssert x.tokens == old and rngToJson(x.rng) == oldRng
    x.reset(); y.reset()
    let low = newExecutionContext(threads=1,backend=backendScalar,memoryLimit=1)
    withContext(low):
      var rejected = false
      try: discard stepBatch([x,y])
      except MemoryLimitError: rejected = true
      doAssert rejected
    shutdown(low)
    doAssert x.tokens == old and rngToJson(x.rng) == oldRng
    rejects: discard stepBatch([x,y])
    x.reset(); y.reset()
    discard stepBatch([x,y])
    echo "✔ stale revisions and memory accounting failure before commit"
shutdown(ctx)

# Runtime dispatch on the actual host (including NEON on ARM) with INT8 packed
# and wider projection tiles. Numeric logits parity also on this context.
let autoCtx = newExecutionContext(threads=budget,backend=backendAuto)
withContext(autoCtx):
  setGlobalSeed(819)
  let m = makeModel(bits=8,width=64)
  cacheParity(m)
  sessionParity(m)
shutdown(autoCtx)
echo "Generation batching qualification: OK"
