## Whole GenerationSession calibration (fixed provisioned pool).
## CSV: per-phase candidate timings and recommendation.
import std/[os, strutils, strformat]
import nimml

const
  Vocab = 1024
  Width = 128
  Prefix = 128
  Capacity = 256
  Decode = 8

proc makeModel(bits: int): LanguageModelLayer =
  var cfg = transformerConfig(Width, 4, Width*3, true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  result = languageModel(Vocab, Capacity, 2, cfg, pkNone)
  result.training = false
  if bits != 32: enableLanguageModelQuant(result, bits)

proc makePrompt(): seq[int] =
  for i in 0..<Prefix: result.add((i*17+3) mod Vocab)

proc factory(bits: int; policy: GenerationCachePolicy; prefill: bool): CpuProbeFactory =
  generationCpuProbeFactory(proc(): LanguageModelLayer = makeModel(bits),
    makePrompt(),Capacity,samplingConfig(temperature=0),policy,
    decodeTokens=if prefill: 0 else: Decode)

proc main() =
  var maxThreads = min(8,cpuProfileBudget())
  var rounds = 3
  var reps = 5
  for arg in commandLineParams():
    if arg.startsWith("--max-threads="): maxThreads = parseInt(arg.split('=')[1])
    elif arg.startsWith("--rounds="): rounds = parseInt(arg.split('=')[1])
    elif arg.startsWith("--reps="): reps = parseInt(arg.split('=')[1])
    else: raise newException(ValueError,"unknown option: " & arg)
  let pool = cpuThreadCandidates(maxThreads)[^1]
  stderr.writeLine(&"nim={NimVersion} arch={hostCPU} isa={cpuIsaName(resolveBackend(backendAuto))} pool={pool} rounds={rounds} reps={reps} width={Width} prefix={Prefix} decode={Decode}")
  echo "bits,cache,phase,threads,median_ms,p95_ms,recommended,samples_ms"
  for bits in [32,8,4]:
    for (name, policy) in [("contiguous",defaultCachePolicy()),("paged",pagedCachePolicy()),
                           ("ring",pagedCachePolicy(ring=true))]:
      for prefill in [true,false]:
        let p = profileCpuThreads(factory(bits,policy,prefill),maxThreads=maxThreads,
          poolThreads=pool,warmup=1,repetitions=reps,rounds=rounds)
        let phase = if prefill: "prefill" else: "decode8"
        for t in p.timings:
          var raw: seq[string]
          for ms in t.samplesMs: raw.add(&"{ms:.6f}")
          let samples = raw.join(";")
          echo &"{bits},{name},{phase},{t.threads},{t.medianMs:.6f},{t.p95Ms:.6f},{t.threads == p.recommendedThreads},{samples}"
        flushFile(stdout)

when isMainModule: main()
