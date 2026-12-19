## Reproducible whole-generation batching throughput comparison.
## Compile on the preceding revision too: it exposes the serial path only.
## The same synthetic model, requests, caps and seeds are used for both modes.
import std/[algorithm, monotimes, times, os, strutils, strformat]
import nimml

type Trial = object
  prefillMs, decodeMs: float64
  outputs: seq[seq[int]]
  kvBytes: int

proc elapsed(start: MonoTime): float64 =
  float64(inNanoseconds(getMonoTime()-start))/1e6

proc makeModel(bits,width,vocab,maxLen: int): LanguageModelLayer =
  setGlobalSeed(20261219)
  var cfg = transformerConfig(width,8,width*3,true)
  cfg.kvHeads = 2
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  cfg.ropeBase = 10000
  result = languageModel(vocab,maxLen,2,cfg,pkNone)
  result.training = false
  if bits != 32: freezeForInference(result,bits)

proc trial(m: LanguageModelLayer; rows: seq[seq[int]]; decode, microbatch: int;
           policy: GenerationCachePolicy; batched: bool): Trial =
  let cfg = samplingConfig(temperature=0)
  var sessions: seq[GenerationSession]
  when declared(newGenerationSessions):
    var requests: seq[GenerationRequest]
    if batched:
      for i,row in rows:
        requests.add(generationRequest(row,row.len+decode+1,cfg,policy,seed=uint64(i+1)))
  let t0 = getMonoTime()
  when declared(newGenerationSessions):
    if batched:
      sessions = newGenerationSessions(m,requests,microbatch)
    else:
      for i,row in rows:
        sessions.add(newGenerationSession(m,row,row.len+decode+1,cfg,policy,seed=uint64(i+1)))
  else:
    doAssert not batched
    for i,row in rows:
      sessions.add(newGenerationSession(m,row,row.len+decode+1,cfg,policy,seed=uint64(i+1)))
  result.prefillMs = elapsed(t0)
  let t1 = getMonoTime()
  for _ in 0..<decode:
    when declared(stepBatch):
      if batched: discard stepBatch(sessions,microbatch)
      else:
        for s in sessions: discard s.step()
    else:
      for s in sessions: discard s.step()
  result.decodeMs = elapsed(t1)
  for i,s in sessions:
    doAssert s.tokens.len == rows[i].len+decode and s.materializeCalls == 0
    result.outputs.add(s.tokens)
    result.kvBytes += s.kvStorageBytes

proc median(samples: seq[float64]): float64 =
  var sorted = samples
  sorted.sort()
  let mid = sorted.len div 2
  if sorted.len mod 2 == 0: (sorted[mid-1]+sorted[mid])/2 else: sorted[mid]

proc raw(samples: seq[float64]): string =
  var strings: seq[string]
  for x in samples: strings.add(&"{x:.6f}")
  strings.join(";")

proc main() =
  var width = 256
  var vocab = 2048
  var prompt = 64
  var decode = 8
  var reps = 5
  var cap = min(4,cpuProfileBudget())
  var maxBatch = 8
  var microbatch = 8
  var onlyBits = 0
  var onlyCache = "all"
  var workload = "all"
  var serialOnly = false
  var includeTokens = false
  var backend = backendAuto
  for arg in commandLineParams():
    if arg == "--serial-only": serialOnly = true; continue
    if arg == "--include-tokens": includeTokens = true; continue
    let parts = arg.split('=')
    if parts.len != 2: raise newException(ValueError,"invalid argument: " & arg)
    case parts[0]
    of "--width": width = parseInt(parts[1])
    of "--vocab": vocab = parseInt(parts[1])
    of "--prompt": prompt = parseInt(parts[1])
    of "--decode": decode = parseInt(parts[1])
    of "--threads": cap = parseInt(parts[1])
    of "--reps": reps = parseInt(parts[1])
    of "--max-batch": maxBatch = parseInt(parts[1])
    of "--microbatch": microbatch = parseInt(parts[1])
    of "--bits": onlyBits = parseInt(parts[1])
    of "--backend":
      case parts[1]
      of "auto": backend = backendAuto
      of "scalar": backend = backendScalar
      of "avx2": backend = backendAvx2
      of "avx512": backend = backendAvx512
      of "neon": backend = backendNeon
      else: raise newException(ValueError,"invalid backend")
    of "--cache": onlyCache = parts[1]
    of "--workload": workload = parts[1]
    else: raise newException(ValueError,"unknown argument: " & arg)
  doAssert width > 0 and width mod 16 == 0 and vocab > 1 and prompt >= 16 and
    decode > 0 and reps > 0 and cap >= 1 and cap <= cpuProfileBudget() and
    maxBatch > 0 and microbatch > 0 and onlyBits in [0,32,8,4] and
    onlyCache in ["all","contiguous","paged"] and workload in ["all","uniform","ragged"]
  when not declared(newGenerationSessions): serialOnly = true
  stderr.writeLine(&"nim={NimVersion} arch={hostCPU} isa={cpuIsaName(resolveBackend(backend))} cap={cap} width={width} vocab={vocab} prefix={prompt} decode={decode} reps={reps} microbatch={microbatch}")
  let ctx = newExecutionContext(threads=cap,backend=backend,deterministic=true)
  echo "bits,cache,workload,batch,threads,mode,prefill_median_ms,decode_median_ms,prefill_tok_s,decode_tok_s,kv_bytes,prefill_samples_ms,decode_samples_ms" & (if includeTokens: ",generated_tokens" else: "")
  withContext(ctx):
    for bits in [32,8,4]:
      if onlyBits != 0 and bits != onlyBits: continue
      let m = makeModel(bits,width,vocab,prompt+14+decode+1)
      for (cache,policy) in [("contiguous",defaultCachePolicy()),("paged",pagedCachePolicy(16))]:
        if onlyCache != "all" and cache != onlyCache: continue
        for shape in ["uniform","ragged"]:
          if workload != "all" and workload != shape: continue
          var sizes: seq[int]
          var n = 1
          while n < maxBatch:
            sizes.add(n)
            if n > maxBatch div 2: break
            n *= 2
          sizes.add(maxBatch)
          for bsz in sizes:
            var rows = newSeq[seq[int]](bsz)
            var prefillTokens = 0
            for b in 0..<bsz:
              let n = prompt+(if shape == "ragged": b mod 3*7 else: 0)
              prefillTokens += n
              for i in 0..<n: rows[b].add((i*17+b*13+1) mod vocab)
            # One warmup pair and alternating order for measured pairs.
            let expected = trial(m,rows,decode,microbatch,policy,false)
            if not serialOnly:
              let warm = trial(m,rows,decode,microbatch,policy,true)
              doAssert warm.outputs == expected.outputs and warm.kvBytes == expected.kvBytes
            var pre: array[2,seq[float64]]
            var dec: array[2,seq[float64]]
            for rep in 0..<reps:
              for j in 0..<(if serialOnly: 1 else: 2):
                let mode = if serialOnly: 0 else: (rep+j) mod 2
                let t = trial(m,rows,decode,microbatch,policy,mode==1)
                doAssert t.outputs == expected.outputs and t.kvBytes == expected.kvBytes
                pre[mode].add(t.prefillMs)
                dec[mode].add(t.decodeMs)
            for mode in 0..<(if serialOnly: 1 else: 2):
              let p = median(pre[mode]); let d = median(dec[mode])
              let name = if mode == 0: "serial" else: "batch"
              let prep = float64(prefillTokens)*1000/p
              let rate = float64(bsz*decode)*1000/d
              let ps = raw(pre[mode]); let ds = raw(dec[mode])
              var tokenReceipt = ""
              if includeTokens:
                var sequences: seq[string]
                for i,output in expected.outputs:
                  var generated: seq[string]
                  for j in rows[i].len..<output.len: generated.add($output[j])
                  sequences.add(generated.join(";"))
                tokenReceipt = "," & sequences.join("|")
              echo &"{bits},{cache},{shape},{bsz},{cap},{name},{p:.6f},{d:.6f},{prep:.3f},{rate:.3f},{expected.kvBytes},{ps},{ds}" & tokenReceipt
            flushFile(stdout)
  shutdown(ctx)

when isMainModule: main()
