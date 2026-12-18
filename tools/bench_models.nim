## Whole-workload latency and thread calibration; no performance CI gates.
## Build: nimble benchModels (defaults); or run build/bench_models directly.
## --max-threads=N --rounds=N --reps=N --case=NAME [--scoped]
import std/[math, os, strutils, strformat]
import nimml

const
  Vocab = 1024
  Width = 128
  Heads = 4
  SeqLen = 128
  Batch = 2
  Depth = 2

proc tokenBatch(batch, count: int): Tensor =
  result = empty([batch, count])
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar((i * 17 + 3) mod Vocab)

proc finite(v: float64) =
  if classify(v) in {fcNan, fcInf, fcNegInf}:
    raise newException(ValueError, "nonfinite benchmark result")

proc checkTensor(t: Tensor) =
  let p = t.contiguous
  for i in 0..<p.numel: finite(float64(p.basePtr[i]))

proc lmProbe(kind: string; moe: bool): CpuProbe =
  var cfg = transformerConfig(Width, Heads, Width * 3, true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  if moe: enableMoe(cfg, nExperts = 4, topK = 2)
  let m = languageModel(Vocab, 512, Depth, cfg, pkNone)
  if kind == "train":
    let tokens = tokenBatch(Batch, SeqLen + 1)
    let opt = adamw(lr = 0.0001'f32, wd = 0.01'f32)
    var loss = 0.0
    result.run = proc() = loss = trainLanguageBatch(m, opt, tokens)
    result.check = proc() = finite(loss)
  elif kind == "prefill":
    # Actual cached prefill, not just un-cached forward, fixed-length prefix.
    m.training = false
    let tokens = tokenBatch(Batch, SeqLen)
    let cache = newLanguageCache(m, Batch, 256)
    var logits: Tensor
    result.prepare = proc() = reset(cache, m.revision)
    result.run = proc() = logits = m.cachedPrefill(tokens, cache)
    result.check = proc() =
      doAssert cache.used == SeqLen
      checkTensor(logits)
  elif kind == "decode":
    m.training = false
    let cache = newLanguageCache(m, 1, 256)
    let prefix = tokenBatch(1, SeqLen)
    discard m.cachedPrefill(prefix, cache)
    let one = tokenBatch(1, 1)
    var logits: Tensor
    result.prepare = proc() = truncate(cache, SeqLen)
    result.run = proc() = logits = m.cachedStep(one, cache)
    result.check = proc() =
      doAssert cache.used == SeqLen + 1
      checkTensor(logits)
  else: raise newException(ValueError, "unknown LM workload")

proc ssmProbe(kind: string): CpuProbe =
  let cfg = ssmConfig(64, nState = 16, expand = 2, convKernel = 4)
  let a = ssmBlock(cfg)
  let b = ssmBlock(cfg)
  let m = sequential(a,b)
  if kind == "train":
    let x = empty([Batch,256,64])
    x.randomUniformInPlace(-0.2,0.2)
    let opt = adamw(lr=0.0001'f32,wd=0.0'f32)
    let target = zeros(x.shape)
    var loss = 0.0
    result.run = proc() =
      zeroModelGrads(m)
      let y = forward(m,x)
      let gy = mseGrad(y,target)
      loss = float64(mseLoss(y,target).basePtr[0])
      discard backward(m,gy)
      step(opt,params(m),grads(m))
    result.check = proc() = finite(loss)
  elif kind == "forward":
    eval(m)
    let x = empty([Batch,256,64])
    x.randomUniformInPlace(-0.2,0.2)
    var y: Tensor
    result.run = proc() = y = forward(m,x)
    result.check = proc() = checkTensor(y)
  elif kind == "decode":
    a.training = false; b.training = false
    let x = empty([1,64])
    x.randomUniformInPlace(-0.2,0.2)
    let sa = newSsmRecurrentState(cfg,1)
    let sb = newSsmRecurrentState(cfg,1)
    var y: Tensor
    for _ in 0..<128:
      discard ssmStep(b,ssmStep(a,x,sa),sb)
    result.run = proc() = y = ssmStep(b,ssmStep(a,x,sa),sb)
    result.check = proc() = checkTensor(y)
  else: raise newException(ValueError, "unknown SSM workload")

proc vaeProbe(kind: string): CpuProbe =
  let m = mlpVae(256, latent = 32, hidden = [256,128], beta = 0.1'f32)
  let x = empty([64,256])
  x.randomUniformInPlace(0,1)
  if kind == "train":
    var loss = 0.0'f32
    let rng = currentExecutionContext().rng
    result.run = proc() = loss = trainVaeStep(m,x,lr=0.0005'f32,rng=rng)
    result.check = proc() = finite(float64(loss))
  elif kind == "forward":
    m.training = false
    var y: Tensor
    result.run = proc() = y = forward(m,x)
    result.check = proc() = checkTensor(y)
  else: raise newException(ValueError, "unknown VAE workload")

proc factory(name: string): CpuProbeFactory =
  result = proc(): CpuProbe =
    case name
    of "transformer_prefill": lmProbe("prefill",false)
    of "transformer_decode": lmProbe("decode",false)
    of "transformer_train": lmProbe("train",false)
    of "moe_prefill": lmProbe("prefill",true)
    of "moe_decode": lmProbe("decode",true)
    of "moe_train": lmProbe("train",true)
    of "ssm_forward": ssmProbe("forward")
    of "ssm_train": ssmProbe("train")
    of "ssm_decode": ssmProbe("decode")
    of "vae_forward": vaeProbe("forward")
    of "vae_train": vaeProbe("train")
    else: raise newException(ValueError, "unknown case: " & name)

proc main() =
  const names = ["transformer_prefill", "transformer_decode", "transformer_train",
    "moe_prefill", "moe_decode", "moe_train", "ssm_forward", "ssm_train",
    "ssm_decode", "vae_forward", "vae_train"]
  var maxThreads = min(16,cpuProfileBudget())
  var rounds = 3
  var reps = 5
  var only = ""
  var scoped = false
  for arg in commandLineParams():
    if arg.startsWith("--max-threads="): maxThreads = parseInt(arg.split('=')[1])
    elif arg.startsWith("--rounds="): rounds = parseInt(arg.split('=')[1])
    elif arg.startsWith("--reps="): reps = parseInt(arg.split('=')[1])
    elif arg.startsWith("--case="): only = arg.split('=')[1]
    elif arg == "--scoped": scoped = true
    else: raise newException(ValueError, "unknown option: " & arg)
  if only != "" and only notin names: raise newException(ValueError, "unknown case: " & only)
  let poolThreads = if scoped: cpuThreadCandidates(maxThreads)[^1] else: 0
  stderr.writeLine(&"nim={NimVersion} arch={hostCPU} isa={cpuIsaName(resolveBackend(backendAuto))} available={cpuProfileBudget()} cap={maxThreads} rounds={rounds} reps={reps} pool={poolThreads}")
  echo "case,threads,median_ms,p95_ms,units_per_sec,unit,recommended,samples,sample_ms"
  for name in names:
    if only != "" and name != only: continue
    let p = profileCpuThreads(factory(name), maxThreads=maxThreads,
      rounds=rounds,repetitions=reps,warmup=2,poolThreads=poolThreads)
    let (units, unit) =
      if name.endsWith("decode"): (1,"tokens")
      elif name.startsWith("ssm"): (Batch*256,"tokens")
      elif name.startsWith("vae"): (64,"examples")
      else: (Batch*SeqLen,"tokens")
    for t in p.timings:
      let speed = if t.medianMs > 0: float64(units)*1000/t.medianMs else: 0.0
      var raw: seq[string]
      for ms in t.samplesMs: raw.add(&"{ms:.6f}")
      let samples = raw.join(";")
      echo &"{name},{t.threads},{t.medianMs:.6f},{t.p95Ms:.6f},{speed:.3f},{unit},{t.threads == p.recommendedThreads},{t.samplesMs.len},{samples}"
    flushFile(stdout)

when isMainModule: main()
