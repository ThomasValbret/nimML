## Single-owner dynamic scheduler, reservation and fairness qualification.
import std/[tables, math, json]
import nimml
import nimml/nn/architectures/transformer/kv_paged

template rejects(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

proc makeModel(bits=32): LanguageModelLayer =
  var cfg = transformerConfig(32,4,64,true)
  cfg.kvHeads = 2
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.ropeBase = 10000
  result = languageModel(64,96,2,cfg,pkLearned)
  result.training = false
  if bits != 32: freezeForInference(result,bits)

let greedy = samplingConfig(temperature=0)
proc req(prompt: openArray[int]; cap: int; page=4; seed=1'u64; eos = -1): GenerationRequest =
  generationRequest(prompt,cap,greedy,pagedCachePolicy(page),seed=seed,eos=eos)

proc verifyStats(s: GenerationScheduler) =
  let st = s.stats
  let c = s.config
  doAssert st.active <= c.maxActive and st.pending <= c.maxPending
  doAssert st.queuedPromptTokens <= c.maxQueuedPromptTokens
  doAssert st.kvAllocatedBytes <= st.kvReservedBytes and st.kvReservedBytes <= c.kvBudgetBytes
  doAssert st.peakKvAllocatedBytes <= st.peakKvReservedBytes and
    st.peakKvReservedBytes <= c.kvBudgetBytes
  doAssert st.accepted == st.completed+st.failed+st.cancelled+uint64(st.active+st.pending)

proc ids(r: GenerationTick; kind: GenerationEventKind): seq[uint64] =
  for e in r.events:
    if e.kind == kind: result.add(e.id)

proc boundsAndFifo(m: LanguageModelLayer) =
  let a = req([1,2],9)
  let b = req([3,4],5)
  let c = req([5,6],5)
  # GQA: two layers, 2 KV heads, dh=8, 2 K/V float32 arrays.
  let perToken = 2*2*2*8*sizeof(Scalar)
  doAssert estimateGenerationKVBytes(m,a) == 12*perToken
  doAssert estimateGenerationKVBytes(m,b) == 8*perToken
  doAssert estimatePagedLanguageCacheBytes(m,1,9,4) == 12*perToken
  doAssert estimateContiguousLanguageCacheBytes(m,1,9) == 9*perToken
  rejects: discard estimateContiguousLanguageCacheBytes(m,high(int),high(int))
  rejects: discard estimatePagedLanguageCacheBytes(m,1,high(int),2)
  rejects: discard generationSchedulerConfig(0)
  let s = newGenerationScheduler(m,generationSchedulerConfig(16*perToken,
    maxActive=4,maxPending=2,maxQueuedPromptTokens=5,maxBatchSize=2,
    maxDecodeRows=2,maxPrefillRequests=3,maxPrefillTokens=4))
  var invalid = a
  invalid.rng = newRng(1)
  rejects: discard s.submit(invalid)
  invalid = a; invalid.prompt[0] = 1000
  rejects: discard s.submit(invalid)
  invalid = a; invalid.cfg.temperature = NaN
  rejects: discard s.submit(invalid)
  doAssert s.submit(req([1],17)).status == gasKvBudgetExceeded
  doAssert s.submit(req([1,2,3,4,5],5)).status == gasPrefillTooLong
  let idA = s.submit(a)
  let idB = s.submit(b)
  doAssert idA.id == 1 and idB.id == 2 and s.submit(c).status == gasQueueFull
  doAssert s.stats.kvReservedBytes == 0 and s.stats.queuedPromptTokens == 4
  let r = s.tick()
  doAssert r.ids(gekAdmitted) == @[1'u64] and r.blockedByKvBudget and r.decodeRows == 0
  doAssert s.stats.kvReservedBytes == 12*perToken and s.stats.kvAllocatedBytes == 4*perToken
  doAssert s.requestStatus(1).state == grsActive and s.requestStatus(2).state == grsQueued
  doAssert s.submit(c).id == 3
  let t = s.tick()
  doAssert t.ids(gekToken) == @[1'u64] and t.ids(gekAdmitted).len == 0
  doAssert t.blockedByKvBudget
  doAssert s.cancel(1) and not s.cancel(1)
  doAssert s.stats.kvReservedBytes == 0 and s.stats.kvAllocatedBytes == 0
  let u = s.tick()
  doAssert u.ids(gekAdmitted) == @[2'u64,3'u64] and u.prefillTokens == 4
  doAssert s.stats.kvReservedBytes == 16*perToken
  doAssert s.cancel(2) and s.requestStatus(2).state == grsUnknown
  doAssert s.cancelAll.len == 1 and s.isIdle
  doAssert s.stats.cancelled == 3
  s.verifyStats()
  # Queue prompt-token backpressure independently of queue count.
  let q = newGenerationScheduler(m,generationSchedulerConfig(100*perToken,
    maxPending=10,maxQueuedPromptTokens=3,maxPrefillTokens=8))
  doAssert q.submit(a).status == gasAccepted
  doAssert q.submit(b).status == gasQueuedTokenLimit
  doAssert q.cancel(1)
  doAssert q.submit(b).id == 2
  discard q.cancelAll()
  q.verifyStats()

proc fairness(m: LanguageModelLayer) =
  let s = newGenerationScheduler(m,generationSchedulerConfig(100_000,
    maxActive=4,maxPending=8,maxBatchSize=2,maxDecodeRows=2,maxPrefillRequests=4,
    maxPrefillTokens=12))
  for i in 0..<4:
    # interleave cache kinds so computed groups differ from queue order
    let r = if i mod 2 == 0: req([1,2],10)
            else: generationRequest([3,4],10,greedy)
    doAssert s.submit(r).id == uint64(i+1)
  doAssert s.tick().ids(gekAdmitted) == @[1'u64,2,3,4]
  doAssert s.tick().ids(gekToken) == @[1'u64,2]
  doAssert s.tick().ids(gekToken) == @[3'u64,4]
  doAssert s.tick().ids(gekToken) == @[1'u64,2]
  doAssert s.requestStatus(1).generated == 2 and s.requestStatus(3).generated == 1
  doAssert s.cancel(4)
  doAssert s.tick().ids(gekToken) == @[3'u64,1]
  discard s.cancelAll()
  s.verifyStats()
  # One full prompt per tick, never pad/split beyond configured work.
  let q = newGenerationScheduler(m,generationSchedulerConfig(100_000,
    maxPrefillTokens=5,maxPrefillRequests=8))
  discard q.submit(req([1,2,3],6)); discard q.submit(req([4,5,6],6))
  doAssert q.tick().prefillTokens == 3 and q.stats.pending == 1
  doAssert q.tick().prefillTokens == 3 and q.stats.pending == 0
  discard q.cancelAll()

proc parity(m: LanguageModelLayer) =
  # Independent expected sessions: random sampling, EOS, capacities, contig &
  # auto/paged, ragged prompts, simultaneous arrivals and changing membership.
  let sampler = samplingConfig(temperature=0.7,topK=8,topP=0.9)
  let greedyRef = newGenerationSession(m,[1,7],8,greedy,seed=5)
  let eos = greedyRef.step()
  var requests = @[
    generationRequest([1,7],8,greedy,eos=eos,seed=5),
    generationRequest([1,3,4,5],13,sampler,pagedCachePolicy(5),seed=7),
    generationRequest([4,2],7,sampler,autoCachePolicy(pagedMinCapacity=4,pageSize=4),seed=13),
    generationRequest([8,2],10,sampler,defaultCachePolicy(),seed=19),
    generationRequest([1,2,3,4],4,greedy,pagedCachePolicy(4),seed=99),
    generationRequest([3,2,1],11,sampler,pagedCachePolicy(5,ring=true),seed=21)]
  var expected = initTable[uint64,seq[int]]()
  var expectedReason = initTable[uint64,GenerationStopReason]()
  for i,r in requests:
    let ss = newGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,r.eos,seed=r.seed)
    let id = uint64(i+1)
    expected[id] = ss.generateN(r.capacity-r.prompt.len)
    expectedReason[id] = if expected[id].len > 0 and expected[id][^1] == r.eos: gsrEos else: gsrCapacity
  let s = newGenerationScheduler(m,generationSchedulerConfig(100_000,
    maxActive=3,maxPending=8,maxBatchSize=2,maxDecodeRows=2,maxPrefillTokens=8))
  var actual = initTable[uint64,seq[int]]()
  var completed = 0
  for i in 0..<3: doAssert s.submit(requests[i]).id == uint64(i+1)
  # Attempt to mutate a queued prompt after submission.
  requests[1].prompt[0] = 63
  var round = 0
  while not s.isIdle or round < 4:
    inc round
    if round == 2:
      for i in 3..<requests.len: doAssert s.submit(requests[i]).id == uint64(i+1)
    let r = s.tick()
    for e in r.events:
      case e.kind
      of gekAdmitted: actual[e.id] = @[]
      of gekToken:
        actual[e.id].add(e.token)
        doAssert e.generated == actual[e.id].len
      of gekCompleted:
        inc completed
        doAssert actual[e.id] == expected[e.id], "request " & $e.id
        doAssert e.reason == expectedReason[e.id]
      of gekFailed,gekCancelled: doAssert false,e.error
    doAssert r.decodeRows <= 2 and r.prefillTokens <= 8
    s.verifyStats()
    doAssert round < 100
  doAssert completed == requests.len and s.stats.kvReservedBytes == 0

type SchedulerHead = ref object of Layer
  delegate: Layer
  calls: seq[tuple[bsz,t,cap:int]]
  failAt: int

method forward(h: SchedulerHead; x: Tensor): Tensor =
  h.calls.add((x.shape[0],x.shape[1],parallelCapacity()))
  if h.calls.len == h.failAt: raise newException(ValueError,"injected scheduler failure")
  forward(h.delegate,x)

proc groupingAndFailure() =
  let m = makeModel()
  let h = SchedulerHead(delegate: m.head)
  m.loraHead = h
  let cap = parallelCapacity()
  let one = CpuThreadProfile(recommendedThreads: 1,isa: activeIsa(),
    deterministic: isDeterministicExecution())
  let many = CpuThreadProfile(recommendedThreads: cap,isa: activeIsa(),
    deterministic: isDeterministicExecution())
  let profiles = generationThreadProfiles(many,one)
  let s = newGenerationScheduler(m,generationSchedulerConfig(200_000,
    maxActive=8,maxPrefillRequests=8,maxBatchSize=2,maxDecodeRows=8))
  var a = req([1,2],8)
  a.profiles = profiles
  # Three same-length/cache rows: groups 2+1, plus one distinct contig row.
  discard s.submit(a); discard s.submit(a); discard s.submit(a)
  discard s.submit(generationRequest([3,4,5],9,greedy))
  m.training = true
  h.failAt = 1
  let p = s.tick()
  doAssert p.ids(gekFailed) == @[1'u64,2] and p.ids(gekAdmitted) == @[3'u64,4]
  doAssert h.calls == @[(2,2,cap),(1,2,cap),(1,3,cap)]
  doAssert m.training and s.stats.active == 2 and s.stats.failed == 2
  h.calls.setLen(0)
  h.failAt = 1
  let d = s.tick()
  doAssert d.ids(gekFailed) == @[3'u64] and d.ids(gekToken) == @[4'u64]
  doAssert h.calls == @[(1,1,1),(1,1,cap)]
  doAssert m.training and parallelCapacity() == cap and s.stats.active == 1
  s.verifyStats()
  discard s.cancelAll()
  s.verifyStats()

proc pageAccounting(m: LanguageModelLayer) =
  let c = newPagedLanguageCache(m,1,13,4)
  discard m.cachedPrefill(tokenIds([1,2,3,4]),c)
  doAssert c.pagesAllocated == 1
  let one = pagedLanguageCacheStorageBytes(c)
  discard m.cachedStep(tokenIds([5]),c)
  doAssert c.pagesAllocated == 2 and pagedLanguageCacheStorageBytes(c) == 2*one
  c.truncate(3)
  doAssert c.pagesAllocated == 2
  discard m.cachedStep(tokenIds([6]),c)
  doAssert c.pagesAllocated == 2
  reset(c,m.revision)
  doAssert c.pagesAllocated == 0 and pagedLanguageCacheStorageBytes(c) == 0
  # Try budgets straddling a low-level page allocation and retry only if
  # the cursor was unmodified. No committed half-page or leaked memory.
  let l = m.backbone.blocks[0].attn
  l.training = false
  let x = zeros([1,1,l.d])
  for bytes in countup(64,4096,64):
    let kv = newPagedKVCache(l,1,13,4)
    let low = newExecutionContext(threads=1,backend=backendScalar,memoryLimit=bytes)
    withContext(low):
      try: discard l.cachedStep(x,kv,0)
      except MemoryLimitError: discard
      if kv.pagesAllocated == 0: doAssert memoryUsed(low) == 0
    if kv.used == 0:
      discard l.cachedStep(x,kv,0)
      doAssert kv.used == 1 and kv.pagesAllocated == 1
    kv.reset(0)
    doAssert kv.pagesAllocated == 0 and memoryUsed(low) == 0
    shutdown(low)

proc failureAndRevision(m: LanguageModelLayer) =
  # Tiny actual execution-context cap, even with ample scheduler KV capacity:
  # prefill fails cleanly and the reservation is released. Subsequent
  # requests run under a healthy context. Model was constructed outside cap.
  let s = newGenerationScheduler(m,generationSchedulerConfig(100_000,maxActive=3))
  let tiny = newExecutionContext(threads=1,backend=backendScalar,memoryLimit=128)
  withContext(tiny):
    discard s.submit(req([1,2],8))
    let r = s.tick()
    doAssert r.ids(gekFailed) == @[1'u64] and s.isIdle
    doAssert r.stats.kvReservedBytes == 0 and memoryUsed(tiny) == 0
  let good = newExecutionContext(threads=1,backend=backendScalar,memoryLimit=1_000_000)
  withContext(good):
    discard s.submit(req([1,2],8))
    doAssert s.tick().ids(gekAdmitted) == @[2'u64]
    doAssert s.stats.kvAllocatedBytes > 0 and memoryUsed(good) > 0
  # Decode failure: with insufficient workspace, affected group ends without
  # publishing an uncommitted token; release reservation and old account.
  withContext(tiny):
    let r = s.tick()
    doAssert r.ids(gekFailed) == @[2'u64] and r.ids(gekToken).len == 0
    doAssert s.isIdle and r.stats.kvReservedBytes == 0 and memoryUsed(tiny) == 0
  doAssert memoryUsed(good) == 0
  shutdown(tiny)
  shutdown(good)
  s.verifyStats()
  discard s.submit(req([2,3],8))
  discard s.tick()
  inc m.revision
  rejects: discard s.tick()
  rejects: discard s.submit(req([1],8))
  doAssert s.stats.active == 1
  doAssert s.cancelAll().len == 1
  s.verifyStats()

proc greedyFastPath() =
  let rng = newRng(21)
  let before = rngToJson(rng)
  doAssert sampleToken([1'f32,3,3,2],rng,greedy,[3]) == 1
  doAssert sampleToken([-5'f32,-2,-2],rng,greedy) == 1
  doAssert sampleToken([0'f32,-0.0'f32],rng,greedy) == 0
  doAssert rngToJson(rng) == before
  rejects: discard sampleToken([10'f32,Scalar(NaN)],rng,greedy)
  rejects: discard sampleToken([10'f32,Scalar(Inf)],rng,greedy)
  rejects: discard sampleToken(newSeq[Scalar](),rng,greedy)
  let penalized = samplingConfig(temperature=0,repetitionPenalty=2.0)
  doAssert sampleToken([3'f32,2],rng,penalized,[0]) == 1

setGlobalSeed(20261219)
let ctx = newExecutionContext(threads=min(4,cpuProfileBudget()),backend=backendAuto)
withContext(ctx):
  let m = makeModel()
  boundsAndFifo(m)
  fairness(m)
  for bits in [32,8,4]:
    let model = makeModel(bits)
    parity(model)
    echo "  parity and round/queue limits bits=",bits
  greedyFastPath()
  groupingAndFailure()
  pageAccounting(m)
  failureAndRevision(m)
shutdown(ctx)
echo "Generation scheduler qualification: OK"
