## Banc d'entraînement MLP / récurrent — échantillons/s, ms/pas, allocations.
## Usage:
##   nimble benchTrain
##   nimble benchTrainSimd
import std/[times, strformat, algorithm, cpuinfo, strutils]
import nimml

proc median(xs: seq[float64]): float64 =
  var s = xs
  sort(s)
  let n = s.len
  if n == 0: return 0.0
  if (n and 1) == 1: s[n div 2]
  else: 0.5 * (s[n div 2 - 1] + s[n div 2])

proc makeTabular(n, dIn, dOut: int, seed: uint64): (Tensor, Tensor) =
  setGlobalSeed(seed)
  var X = empty([n, dIn])
  var Y = empty([n, dOut])
  X.randomUniformInPlace(-0.5, 0.5)
  Y.randomUniformInPlace(-0.5, 0.5)
  (X, Y)

proc makeSeq(n, t, dIn, dOut: int, seed: uint64): (Tensor, Tensor) =
  setGlobalSeed(seed)
  var X = empty([n, t, dIn])
  var Y = empty([n, dOut])
  X.randomUniformInPlace(-0.5, 0.5)
  Y.randomUniformInPlace(-0.5, 0.5)
  (X, Y)

proc benchMlp(batch, dIn, hidden, dOut, warmup, reps: int; fused: bool):
    tuple[msStep, samplesPerSec: float64, allocs: int] =
  let (X, Y) = makeTabular(batch * 8, dIn, dOut, 0xBEEF'u64)
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, batch, shuffle = false, dropLast = true)
  let m =
    if fused:
      mlp([dIn, hidden, hidden, dOut], daRelu, daNone)
    else:
      sequential(
        dense(dIn, hidden), activationLayer("relu"),
        dense(hidden, hidden), activationLayer("relu"),
        dense(hidden, dOut))
  let loss = lossMSE()
  let opt = adam(lr = 1e-3'f32)
  configure(m, opt, loss, prepareOptimizations = true)
  prepareEpoch(dl)
  let (xb0, yb0) = takeBatch(dl, 0)
  for _ in 0..<warmup:
    discard trainStep(m, xb0, yb0, loss, opt, dmManual, 0.0'f32)
  resetBufferAllocCount()
  var samples = newSeq[float64](reps)
  for i in 0..<reps:
    let t0 = epochTime()
    discard trainStep(m, xb0, yb0, loss, opt, dmManual, 0.0'f32)
    samples[i] = epochTime() - t0
  let med = median(samples)
  let allocs = bufferAllocCount()
  (med * 1e3, float64(batch) / med, allocs)

const hasRecurrent = compiles((let _ = gruLayer(4, 8)))

proc benchRecurrent(kind: string, batch, seqLen, dIn, hidden, dOut,
                    warmup, reps: int):
    tuple[msStep, samplesPerSec: float64, allocs: int] =
  when not hasRecurrent:
    ## Couches récurrentes absentes : marqueur pour la baseline pré-implémentation.
    discard kind; discard batch; discard seqLen; discard dIn
    discard hidden; discard dOut; discard warmup; discard reps
    (-1.0, -1.0, -1)
  else:
    let (X, Y) = makeSeq(batch * 4, seqLen, dIn, dOut, 0xC0FFEE'u64)
    let ds = tensorDataset(X, Y)
    let dl = dataLoader(ds, batch, shuffle = false, dropLast = true)
    let cell =
      case kind
      of "rnn": rnnLayer(dIn, hidden)
      of "gru": gruLayer(dIn, hidden)
      of "lstm": lstmLayer(dIn, hidden)
      else: raise newException(ValueError, "kind=" & kind)
    let head = dense(hidden, dOut)
    let m = sequential(cell, head)
    let loss = lossMSE()
    let opt = adam(lr = 1e-3'f32)
    configure(m, opt, loss, prepareOptimizations = true)
    prepareEpoch(dl)
    let (xb0, yb0) = takeBatch(dl, 0)
    for _ in 0..<warmup:
      discard trainStep(m, xb0, yb0, loss, opt, dmManual, 0.0'f32)
    resetBufferAllocCount()
    var samples = newSeq[float64](reps)
    for i in 0..<reps:
      let t0 = epochTime()
      discard trainStep(m, xb0, yb0, loss, opt, dmManual, 0.0'f32)
      samples[i] = epochTime() - t0
    let med = median(samples)
    (med * 1e3, float64(batch) / med, bufferAllocCount())

proc main() =
  let profile =
    when defined(avx2): "avx2-dispatch"
    else: "portable"
  echo &"nimML train bench profile={profile} isa={cpuIsaName(activeIsa())} nim={NimVersion} cpus={countProcessors()}"
  echo "name,ms_step_median,samples_per_sec,allocs_during_reps"
  let mlp = benchMlp(64, 64, 128, 16, warmup = 5, reps = 21, fused = false)
  echo &"mlp_64x64-128-16,{mlp.msStep:.4f},{mlp.samplesPerSec:.1f},{mlp.allocs}"
  let mlpF = benchMlp(64, 64, 128, 16, warmup = 5, reps = 21, fused = true)
  echo &"mlp_fused_64x64-128-16,{mlpF.msStep:.4f},{mlpF.samplesPerSec:.1f},{mlpF.allocs}"
  for kind in ["rnn", "gru", "lstm"]:
    let r = benchRecurrent(kind, 32, 32, 32, 64, 8, warmup = 3, reps = 11)
    if r.msStep < 0:
      echo &"{kind}_32x32x32h64,NA,NA,NA"
    else:
      echo &"{kind}_32x32x32h64,{r.msStep:.4f},{r.samplesPerSec:.1f},{r.allocs}"

when isMainModule:
  main()
