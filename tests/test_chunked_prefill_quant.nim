## Paired quantized projections and resumable scheduler prefill.
import std/[tables,math]
import nimml

template rejects(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

proc projectionParity() =
  for backend in [backendScalar,backendAuto]:
    let ctx = newExecutionContext(threads=min(4,cpuProfileBudget()),backend=backend)
    withContext(ctx):
      for bits in [4,8]:
        for dims in [(64,64),(65,97),(127,65),(32,31),(256,257),(257,259)]:
          let (inf,outf) = dims
          let dense = seqLinear(inf,outf)
          let q = quantizedLinear(dense,bits)
          # Exercise both packed INT8 and code-only checkpoint format.
          let codeOnly = quantLinearFromPacked(inf,outf,bits,@[],q.codes,q.scales,q.bias)
          for layer in [q,codeOnly]:
            for rows in [1,2,3,5,8,17]:
              let x = empty([rows,1,inf])
              x.randomUniformInPlace(-2,2)
              let actual = forward(layer,x)
              for i in 0..<rows:
                let refRow = forward(layer,x.slice(0,i,i+1))
                for j in 0..<outf:
                  let a = actual.basePtr[i*outf+j]; let b = refRow.basePtr[j]
                  # Scalar/code kernels retain exact float64 accumulation;
                  # target SIMD has the same lane reductions and tail.
                  if backend == backendScalar or bits == 4 or layer.packedI8.len == 0:
                    doAssert a == b, "paired scalar mismatch"
                  else:
                    doAssert abs(a-b) <= 2e-6'f32*(1+max(abs(a),abs(b))), "paired SIMD mismatch"
              doAssert quantizedStorageBytes(layer) > 0
    shutdown(ctx)

proc model(bits: int; pos: PositionKind = pkLearned): LanguageModelLayer =
  var cfg = transformerConfig(64,4,128,true)
  cfg.kvHeads = 2
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.ropeBase = 10000
  cfg.window = 15
  cfg.slopes = @[0.01,0.02,0.03,0.04]
  result = languageModel(64,128,2,cfg,pos)
  result.training = false
  if bits != 32: freezeForInference(result,bits)

proc tokens(n,seed:int): seq[int] =
  for i in 0..<n: result.add((i*7+seed) mod 63+1)

let greedy = samplingConfig(temperature=0)
proc lowLevel(m: LanguageModelLayer; policy: GenerationCachePolicy) =
  let r0 = generationRequest(tokens(13,1),20,greedy,policy,seed=8)
  let r1 = generationRequest(tokens(15,9),22,samplingConfig(temperature=0.7,topK=8),policy,seed=19)
  let h0 = beginGenerationPrefill(m,r0)
  let h1 = beginGenerationPrefill(m,r1)
  doAssert h0.prefillProgress == (0,13) and h1.prefillProgress == (0,15)
  rejects: discard finishGenerationPrefill(h0)
  rejects: advanceGenerationPrefillBatch([h0,h0],2)
  rejects: advanceGenerationPrefillBatch([h0,h1],14)
  advanceGenerationPrefillBatch([h1],2)
  advanceGenerationPrefillBatch([h0,h1],4)
  doAssert h0.prefillProgress == (4,13) and h1.prefillProgress == (6,15)
  advanceGenerationPrefillBatch([h0,h1],7)
  advanceGenerationPrefillBatch([h0,h1],2)
  let s0 = finishGenerationPrefill(h0)
  let s1 = finishGenerationPrefill(h1)
  rejects: discard finishGenerationPrefill(h0)
  rejects: advanceGenerationPrefillBatch([h0],1)
  let refs = newGenerationSessions(m,[r0,r1])
  doAssert s0.tokens == refs[0].tokens and s1.tokens == refs[1].tokens
  doAssert s0.kvStorageBytes == refs[0].kvStorageBytes
  doAssert s1.kvStorageBytes == refs[1].kvStorageBytes
  doAssert generateBatchN([s0,s1],7) == generateBatchN(refs,7)
  doAssert s0.materializeCalls == 0 and s1.materializeCalls == 0

proc verify(s: GenerationScheduler) =
  let st = s.stats
  doAssert st.prefilling <= st.active and st.active <= s.config.maxActive
  doAssert st.accepted == st.completed+st.failed+st.cancelled+uint64(st.active+st.pending)
  doAssert st.kvAllocatedBytes <= st.kvReservedBytes and st.kvReservedBytes <= s.config.kvBudgetBytes
  doAssert st.peakKvAllocatedBytes <= st.peakKvReservedBytes and
    st.peakKvReservedBytes <= s.config.kvBudgetBytes

proc scheduled(m: LanguageModelLayer) =
  let cfg = generationSchedulerConfig(200_000,maxActive=3,maxPending=12,
    maxPrefillRequests=2,maxPrefillTokens=6,prefillChunkSize=3,maxBatchSize=2,maxDecodeRows=2)
  let s = newGenerationScheduler(m,cfg)
  let reqs = @[
    generationRequest(tokens(2,1),12,greedy,pagedCachePolicy(4),seed=1),
    generationRequest(tokens(19,2),24,greedy,pagedCachePolicy(5),seed=2),
    generationRequest(tokens(11,3),17,samplingConfig(temperature=0.7,topK=6),defaultCachePolicy(),seed=3),
    generationRequest(tokens(9,4),9,greedy,pagedCachePolicy(4,ring=true),seed=4),
    generationRequest(tokens(8,5),16,greedy,autoCachePolicy(pagedMinCapacity=4,pageSize=4),seed=5)]
  var expected,actual = initTable[uint64,seq[int]]()
  var admitted = initTable[uint64,bool]()
  for i,r in reqs:
    let ss = newGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,r.eos,seed=r.seed)
    expected[uint64(i+1)] = ss.generateN(r.capacity-r.prompt.len)
    actual[uint64(i+1)] = @[]
    doAssert s.submit(r).id == uint64(i+1)
  var rounds,completed = 0
  var simultaneous = false
  while not s.isIdle:
    let t = s.tick()
    inc rounds
    if t.prefillTokens > 0 and t.decodeRows > 0: simultaneous = true
    doAssert t.prefillTokens <= 6 and t.prefillRequests <= 2 and t.decodeRows <= 2
    for e in t.events:
      case e.kind
      of gekAdmitted:
        doAssert not admitted.hasKey(e.id)
        admitted[e.id] = true
      of gekToken:
        doAssert admitted.hasKey(e.id)
        actual[e.id].add(e.token)
        doAssert e.generated == actual[e.id].len
      of gekCompleted:
        inc completed
        doAssert actual[e.id] == expected[e.id], "scheduler token mismatch"
      else: doAssert false,e.error
    for i in 1..reqs.len:
      let status = s.requestStatus(uint64(i))
      if status.prefillInProgress:
        doAssert status.prefilledTokens < status.promptTokens and not admitted.hasKey(uint64(i))
        doAssert status.generated == 0
    s.verify()
    doAssert rounds < 100
  doAssert simultaneous and completed == reqs.len and s.stats.kvReservedBytes == 0

proc cancellationAndQuota(m: LanguageModelLayer) =
  let r = generationRequest(tokens(13,1),16,greedy,pagedCachePolicy(4))
  let bytes = estimateGenerationKVBytes(m,r)
  let s = newGenerationScheduler(m,generationSchedulerConfig(bytes,maxActive=3,
    maxPrefillTokens=4,prefillChunkSize=2,maxPrefillRequests=2))
  doAssert s.submit(r).id == 1 and s.submit(r).id == 2
  let t = s.tick()
  doAssert t.prefillTokens == 2 and t.blockedByKvBudget and t.stats.prefilling == 1
  doAssert t.events.len == 0 and t.stats.kvReservedBytes == bytes
  let status = s.requestStatus(1)
  doAssert status.prefilledTokens == 2 and status.prefillInProgress
  doAssert status.allocatedBytes > 0 and status.allocatedBytes < bytes
  doAssert s.cancel(1) and s.stats.kvReservedBytes == 0
  doAssert s.tick().stats.prefilling == 1
  doAssert s.cancelAll.len == 1 and s.isIdle
  s.verify()
  rejects: discard generationSchedulerConfig(bytes,maxPrefillTokens=2,prefillChunkSize=3)
  let old = newGenerationScheduler(m,generationSchedulerConfig(bytes,maxPrefillTokens=4))
  doAssert old.submit(r).status == gasPrefillTooLong
  # The chunk API rejects shared RNG and stale revision, without executing.
  var invalid = r; invalid.rng = newRng(1)
  rejects: discard beginGenerationPrefill(m,invalid)
  let h = beginGenerationPrefill(m,r)
  advanceGenerationPrefillBatch([h],2)
  inc m.revision
  rejects: advanceGenerationPrefillBatch([h],2)
  doAssert h.prefillProgress == (2,13)

type BombHead = ref object of Layer
  delegate: Layer
  calls,failAt: int
  shapes: seq[seq[int]]

method forward(h: BombHead; x: Tensor): Tensor =
  inc h.calls
  h.shapes.add(x.shape)
  if h.calls == h.failAt: raise newException(ValueError,"injected partial prompt failure")
  forward(h.delegate,x)

proc failures() =
  let m = model(32)
  let h = BombHead(delegate: m.head)
  m.loraHead = h
  let r = generationRequest(tokens(12,1),16,greedy,pagedCachePolicy(4))
  let c = generationRequest(tokens(12,2),16,greedy,defaultCachePolicy())
  let s = newGenerationScheduler(m,generationSchedulerConfig(200_000,
    maxActive=4,maxPrefillTokens=9,prefillChunkSize=3,maxPrefillRequests=3))
  discard s.submit(r); discard s.submit(r); discard s.submit(c)
  let first = s.tick()
  doAssert first.stats.prefilling == 3 and h.shapes[0][0..1] == @[2,3]
  h.failAt = h.calls+1
  let second = s.tick()
  var failed: seq[uint64]
  for e in second.events:
    if e.kind == gekFailed: failed.add(e.id)
    doAssert e.kind != gekToken
  doAssert failed == @[1'u64,2] and second.stats.prefilling == 1
  doAssert s.requestStatus(3).prefilledTokens == 6 and second.stats.kvReservedBytes == estimateGenerationKVBytes(m,c)
  discard s.cancelAll()
  s.verify()
  # Low-level group is poisoned on execution failure, never exposed as ready.
  h.failAt = h.calls+1
  let a = beginGenerationPrefill(m,r)
  let b = beginGenerationPrefill(m,r)
  rejects: advanceGenerationPrefillBatch([a,b],3)
  doAssert a.prefillProgress == (0,12)
  rejects: advanceGenerationPrefillBatch([a],3)
  rejects: discard finishGenerationPrefill(a)

setGlobalSeed(20261219)
projectionParity()
let ctx = newExecutionContext(threads=min(4,cpuProfileBudget()),backend=backendAuto)
withContext(ctx):
  for bits in [32,4,8]:
    let m = model(bits)
    for policy in [defaultCachePolicy(),pagedCachePolicy(5),pagedCachePolicy(5,ring=true)]:
      lowLevel(m,policy)
    scheduled(m)
    echo "  paired projections and chunked prefill parity bits=",bits
  cancellationAndQuota(model(32))
  failures()
shutdown(ctx)
echo "Chunked prefill and quantized pair qualification: OK"
