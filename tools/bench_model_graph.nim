## Banc Sequential vs graphe linéaire (même Dense×3) — ms/pas, allocs.
## Usage: nimble benchModelGraph
import std/[times, strformat, algorithm, strutils]
import nimml
import nimml/nn/layers/linear as denseLayers

proc median(xs: seq[float64]): float64 =
  var s = xs
  sort(s)
  let n = s.len
  if n == 0: return 0.0
  if (n and 1) == 1: s[n div 2]
  else: 0.5 * (s[n div 2 - 1] + s[n div 2])

proc buildSequential(dIn, h, dOut: int; seed: uint64): Model =
  setGlobalSeed(seed)
  let a = denseLayers.dense(dIn, h, "a")
  let b = denseLayers.dense(h, h, "b")
  let c = denseLayers.dense(h, dOut, "c")
  sequential(a, activationLayer("relu"), b, activationLayer("relu"), c)

proc buildGraphChain(dIn, h, dOut: int; seed: uint64): Model =
  setGlobalSeed(seed)
  let a = denseLayers.dense(dIn, h, "a")
  let b = denseLayers.dense(h, h, "b")
  let c = denseLayers.dense(h, dOut, "c")
  let g = graph("chain")
  let x = g.input("input")
  let h1 = g.node(a, x, name = "a")
  let r1 = g.node(activationLayer("relu", "relu1"), h1, name = "r1")
  let h2 = g.node(b, r1, name = "b")
  let r2 = g.node(activationLayer("relu", "relu2"), h2, name = "r2")
  discard g.output(g.node(c, r2, name = "c"))
  build(g)

proc benchFwdBwd(m: Model; batch, dIn, dOut, warmup, reps: int):
    tuple[ms: float64, allocs: int] =
  var x = empty([batch, dIn])
  x.randomUniformInPlace(-0.5, 0.5)
  let gy = ones([batch, dOut])
  for _ in 0..<warmup:
    zeroModelGrads(m)
    discard forward(m, x)
    discard backward(m, gy)
  resetBufferAllocCount()
  var samples = newSeq[float64](reps)
  for i in 0..<reps:
    zeroModelGrads(m)
    let t0 = epochTime()
    discard forward(m, x)
    discard backward(m, gy)
    samples[i] = epochTime() - t0
  (median(samples) * 1e3, bufferAllocCount())

proc benchTrain(m: Model; batch, dIn, dOut, warmup, reps: int):
    tuple[ms: float64, allocs: int] =
  let X = empty([batch * 4, dIn])
  let Y = empty([batch * 4, dOut])
  X.randomUniformInPlace(-0.5, 0.5)
  Y.randomUniformInPlace(-0.5, 0.5)
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, batch, shuffle = false, dropLast = true)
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
  (median(samples) * 1e3, bufferAllocCount())

when isMainModule:
  const
    batch = 64
    dIn = 128
    hidden = 256
    dOut = 32
    warmup = 8
    reps = 31

  echo "bench_model_graph  batch=", batch, "  dIn=", dIn,
       "  hidden=", hidden, "  dOut=", dOut
  echo "-".repeat(64)

  let seqM = buildSequential(dIn, hidden, dOut, 0xA11CE'u64)
  let graphM = buildGraphChain(dIn, hidden, dOut, 0xA11CE'u64)

  let (seqFb, seqFbA) = benchFwdBwd(seqM, batch, dIn, dOut, warmup, reps)
  let (grFb, grFbA) = benchFwdBwd(graphM, batch, dIn, dOut, warmup, reps)
  let ratioFb = if seqFb > 0: grFb / seqFb else: 0.0
  echo &"fwd+bwd  sequential  {seqFb:8.3f} ms  allocs={seqFbA}"
  echo &"fwd+bwd  graph       {grFb:8.3f} ms  allocs={grFbA}  ratio={ratioFb:.3f}"

  let seqT = buildSequential(dIn, hidden, dOut, 0xB0B0'u64)
  let graphT = buildGraphChain(dIn, hidden, dOut, 0xB0B0'u64)
  let (seqTr, seqTrA) = benchTrain(seqT, batch, dIn, dOut, warmup, reps)
  let (grTr, grTrA) = benchTrain(graphT, batch, dIn, dOut, warmup, reps)
  let ratioTr = if seqTr > 0: grTr / seqTr else: 0.0
  echo &"trainStep sequential {seqTr:8.3f} ms  allocs={seqTrA}"
  echo &"trainStep graph      {grTr:8.3f} ms  allocs={grTrA}  ratio={ratioTr:.3f}"
  echo "-".repeat(64)
  if ratioFb > 1.05 or ratioTr > 1.05:
    echo "NOTE: graph slower than Sequential by >5% (see ratios above)"
  else:
    echo "OK: graph within ~5% of Sequential on linear chain"
