## Long arrival while one short session is decoding. Same scheduler and
## requests, only chunk size changes. Records per-tick stalls and wall time.
import std/[algorithm,monotimes,times,strformat,strutils,sequtils,os]
import nimml

type Trial = object
  total,maxTick,shortGap,longReady: float64
  outputs: seq[seq[int]]
  ticks,peak: int

proc ms(start: MonoTime): float64 = float64(inNanoseconds(getMonoTime()-start))/1e6
proc median(xs: seq[float64]): float64 =
  var copy = xs
  copy.sort()
  copy[copy.len div 2]

proc trial(m: LanguageModelLayer; reqs: seq[GenerationRequest]; chunk: int): Trial =
  var quota = 0
  for r in reqs: quota += estimateGenerationKVBytes(m,r)
  let s = newGenerationScheduler(m,generationSchedulerConfig(quota,
    maxActive=2,maxBatchSize=2,maxDecodeRows=2,maxPrefillRequests=2,
    maxPrefillTokens=128,prefillChunkSize=chunk))
  result.outputs = newSeq[seq[int]](reqs.len)
  doAssert s.submit(reqs[0]).status == gasAccepted
  discard s.tick() # initial short prompt, outside the measurement
  doAssert s.submit(reqs[1]).status == gasAccepted
  let start = getMonoTime()
  var lastShort = start
  while not s.isIdle:
    let tickStart = getMonoTime()
    let report = s.tick()
    let tickElapsed = ms(tickStart)
    inc result.ticks
    result.maxTick = max(result.maxTick,tickElapsed)
    if chunk>0: doAssert report.prefillTokens <= chunk
    doAssert report.stats.kvAllocatedBytes <= report.stats.kvReservedBytes
    for e in report.events:
      case e.kind
      of gekToken:
        result.outputs[int(e.id)-1].add(e.token)
        if e.id == 1:
          result.shortGap = max(result.shortGap,ms(lastShort))
          lastShort = getMonoTime()
      of gekAdmitted:
        if e.id == 2: result.longReady = ms(start)
      of gekFailed,gekCancelled: doAssert false,e.error
      else: discard
  result.total = ms(start)
  result.peak = s.stats.peakKvAllocatedBytes
  doAssert s.stats.completed == 2 and s.stats.kvReservedBytes == 0

let threads = if paramCount()>0: parseInt(paramStr(1)) else: min(4,cpuProfileBudget())
let reps = if paramCount()>1: parseInt(paramStr(2)) else: 5
let ctx = newExecutionContext(threads=threads,deterministic=true)
echo "bits,chunk,threads,ticks,median_total_ms,median_max_tick_ms,median_short_gap_ms,median_long_ready_ms,peak_kv_payload,total_samples_ms,max_tick_samples_ms,short_gap_samples_ms,long_ready_samples_ms"
withContext(ctx):
  for bits in [32,4,8]:
    setGlobalSeed(20261219)
    var cfg = transformerConfig(256,8,768,true)
    cfg.kvHeads = 2
    cfg.norm = snRms
    cfg.ffn = ffSwiGlu
    cfg.ropeBase = 10000
    let m = languageModel(2048,192,2,cfg,pkNone)
    m.training = false
    if bits != 32: freezeForInference(m,bits)
    var prompt: seq[int]
    for i in 0..<128: prompt.add((i*17+1) mod 2048)
    let reqs = @[generationRequest([1,2,3,4,5,6,7,8],32,
        samplingConfig(temperature=0),pagedCachePolicy(16),seed=1),
      generationRequest(prompt,136,samplingConfig(temperature=0),pagedCachePolicy(16),seed=2)]
    let reference = trial(m,reqs,0).outputs
    let chunks = [0,16,32]
    var totals,maxTicks,gaps,ready: array[3,seq[float64]]
    var peaks,ticks: array[3,int]
    for chunk in chunks: doAssert trial(m,reqs,chunk).outputs == reference
    for rep in 0..<reps:
      for j in 0..<chunks.len:
        let k = (rep+j) mod chunks.len
        let t = trial(m,reqs,chunks[k])
        doAssert t.outputs == reference
        totals[k].add(t.total); maxTicks[k].add(t.maxTick)
        gaps[k].add(t.shortGap); ready[k].add(t.longReady)
        peaks[k] = max(peaks[k],t.peak); ticks[k] = t.ticks
    for k,chunk in chunks:
      let a=totals[k].mapIt($it).join(";")
      let b=maxTicks[k].mapIt($it).join(";")
      let c=gaps[k].mapIt($it).join(";")
      let d=ready[k].mapIt($it).join(";")
      echo &"{bits},{chunk},{threads},{ticks[k]},{median(totals[k]):.6f},{median(maxTicks[k]):.6f},{median(gaps[k]):.6f},{median(ready[k]):.6f},{peaks[k]},{a},{b},{c},{d}"
shutdown(ctx)
