## Synthetic arrival backlog: dynamic slot reuse vs serial generation and
## the pre-existing manual batching API on the same revision and workload.
## Compile against the preceding revision too (scheduler section conditional).
import std/[algorithm, monotimes, times, os, strutils, strformat, sequtils]
import nimml

type Trial = object
  ms: float64
  outputs: seq[seq[int]]
  peakKv: int

proc ms(start: MonoTime): float64 =
  float64(inNanoseconds(getMonoTime()-start))/1e6

proc median(samples: seq[float64]): float64 =
  var tmp = samples
  tmp.sort()
  tmp[tmp.len div 2]

proc makeModel(bits,width,vocab: int): LanguageModelLayer =
  setGlobalSeed(20261219)
  var cfg = transformerConfig(width,8,width*3,true)
  cfg.kvHeads = 2
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.ropeBase = 10000
  result = languageModel(vocab,96,2,cfg,pkNone)
  result.training = false
  if bits != 32: freezeForInference(result,bits)

proc requestsFor(n,vocab: int): seq[GenerationRequest] =
  for i in 0..<n:
    var prompt: seq[int]
    for j in 0..<32+(i mod 3)*7: prompt.add((i*13+j*17+1) mod vocab)
    result.add(generationRequest(prompt,prompt.len+4+(i mod 4)*4,
      samplingConfig(temperature=0),pagedCachePolicy(8),seed=uint64(i+1)))

proc trial(m: LanguageModelLayer; reqs: seq[GenerationRequest]; active: int;
           mode: string): Trial =
  result.outputs = newSeq[seq[int]](reqs.len)
  let start = getMonoTime()
  if mode == "serial":
    for i,r in reqs:
      let s = newGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,seed=r.seed)
      result.outputs[i] = s.generateN(r.capacity-r.prompt.len)
      result.peakKv = max(result.peakKv,s.kvStorageBytes)
      doAssert s.materializeCalls == 0
  elif mode == "manual":
    # FIFO dynamic replacement using just the previous API. Same order,
    # no extra memory or token constraints beyond active count.
    var sessions: seq[GenerationSession]
    var ids: seq[int]
    var next = 0
    while next < reqs.len or sessions.len > 0:
      let outp = stepBatch(sessions,active)
      var kept: seq[GenerationSession]
      var keptIds: seq[int]
      for i,s in sessions:
        if outp[i] >= 0: result.outputs[ids[i]].add(outp[i])
        if not s.finished:
          kept.add(s)
          keptIds.add(ids[i])
        else: doAssert s.materializeCalls == 0
      sessions = move(kept); ids = move(keptIds)
      let n = min(active-sessions.len,reqs.len-next)
      if n > 0:
        let newSessions = newGenerationSessions(m,reqs[next..<next+n],active)
        for i,s in newSessions:
          sessions.add(s); ids.add(next+i)
        next += n
      var resident = 0
      for s in sessions: resident += s.kvStorageBytes
      result.peakKv = max(result.peakKv,resident)
  else:
    when declared(newGenerationScheduler):
      # Reserve the maximum possible sum at the selected active limit.
      var maxReservation = 0
      for r in reqs: maxReservation = max(maxReservation,estimateGenerationKVBytes(m,r))
      let s = newGenerationScheduler(m,generationSchedulerConfig(active*maxReservation,
        maxActive=active,maxPending=reqs.len,maxQueuedPromptTokens=96*reqs.len,
        maxBatchSize=active,maxDecodeRows=active,maxPrefillRequests=active,
        maxPrefillTokens=96*active))
      for r in reqs: doAssert s.submit(r).status == gasAccepted
      while not s.isIdle:
        let t = s.tick()
        for e in t.events:
          case e.kind
          of gekToken: result.outputs[int(e.id)-1].add(e.token)
          of gekFailed,gekCancelled: doAssert false,e.error
          else: discard
        doAssert t.stats.kvAllocatedBytes <= t.stats.kvReservedBytes
      doAssert s.stats.completed == uint64(reqs.len) and s.stats.kvReservedBytes == 0
      result.peakKv = s.stats.peakKvAllocatedBytes
    else:
      raise newException(ValueError,"scheduler unavailable on this revision")
  result.ms = ms(start)

proc sampleBench(reps: int) =
  echo "vocab,calls,median_ms,samples_ms"
  for vocab in [32000,128000]:
    var logits = newSeq[Scalar](vocab)
    for i in 0..<vocab: logits[i] = Scalar((i*73 mod 1031)-512)
    logits[vocab-1] = 1000
    let r = newRng(1)
    let cfg = samplingConfig(temperature=0)
    var samples: seq[float64]
    let calls = 32
    discard sampleToken(logits,r,cfg)
    for _ in 0..<reps:
      let start = getMonoTime()
      for _ in 0..<calls: doAssert sampleToken(logits,r,cfg) == vocab-1
      samples.add(ms(start))
    let sampleStr = samples.mapIt($it).join(";")
    echo &"{vocab},{calls},{median(samples):.6f},{sampleStr}"

proc main() =
  var threads = min(4,cpuProfileBudget())
  var reps = 3
  var width = 256
  var vocab = 4096
  var count = 16
  var samplingOnly = false
  for arg in commandLineParams():
    if arg == "--sampling": samplingOnly = true; continue
    let p = arg.split('=')
    doAssert p.len == 2
    case p[0]
    of "--threads": threads = parseInt(p[1])
    of "--reps": reps = parseInt(p[1])
    of "--width": width = parseInt(p[1])
    of "--vocab": vocab = parseInt(p[1])
    of "--requests": count = parseInt(p[1])
    else: raise newException(ValueError,"unknown option")
  doAssert threads > 0 and threads <= cpuProfileBudget() and
    reps > 0 and width > 0 and width mod 16 == 0 and vocab > 1 and count >= 8
  if samplingOnly:
    sampleBench(reps)
    return
  let ctx = newExecutionContext(threads=threads,deterministic=true)
  echo "bits,active,mode,requests,tokens,threads,median_ms,tokens_s,peak_kv_payload,samples_ms"
  withContext(ctx):
    for bits in [32,8,4]:
      let m = makeModel(bits,width,vocab)
      let reqs = requestsFor(count,vocab)
      var tokens = 0
      for r in reqs: tokens += r.capacity-r.prompt.len
      let oracle = trial(m,reqs,1,"serial")
      for active in [4,8]:
        var modes = @["serial","manual"]
        when declared(newGenerationScheduler): modes.add("scheduler")
        var samples = newSeq[seq[float64]](modes.len)
        var peak = newSeq[int](modes.len)
        for _ in 0..<1:
          for mode in modes: doAssert trial(m,reqs,active,mode).outputs == oracle.outputs
        for rep in 0..<reps:
          for j in 0..<modes.len:
            let i = (rep+j) mod modes.len
            let t = trial(m,reqs,active,modes[i])
            doAssert t.outputs == oracle.outputs
            samples[i].add(t.ms)
            peak[i] = max(peak[i],t.peakKv)
        for i,mode in modes:
          let med = median(samples[i])
          let sampleStr = samples[i].mapIt($it).join(";")
          echo &"{bits},{active},{mode},{count},{tokens},{threads},{med:.6f},{tokens.float64*1000/med:.3f},{peak[i]},{sampleStr}"
  shutdown(ctx)

main()
