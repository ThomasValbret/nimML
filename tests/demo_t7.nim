## Régression 2D avec train/test split, standardisation et DataLoader.
import std/strformat
import nimml

setGlobalSeed(42)
const N = 200
var X = empty([N, 2])
var Y = empty([N, 1])
for i in 0..<N:
  let x0 = float64(globalRng().uniform(-2.0, 2.0))
  let x1 = float64(globalRng().uniform(-2.0, 2.0))
  X.basePtr[i*2] = Scalar(x0)
  X.basePtr[i*2+1] = Scalar(x1)
  Y.basePtr[i] = Scalar(2.0 * x0 - 0.5 * x1 + 0.1 * float64(globalRng().normal()))

let ds = tensorDataset(X, Y)
let (tr, te) = trainTestSplit(ds, 0.25'f32, newRng(1))
let zP = fitStandardize(tr)
let trM = mapped(tr, standardizeTransform(zP))
let teM = mapped(te, standardizeTransform(zP))
let dl = dataLoader(trM, 16, shuffle = true, rng = newRng(2))
var nSeen = 0
for (xb, yb) in dl.batches():
  nSeen += xb.shape[0]
echo &"demo_t7: train={tr.len} test={te.len} batches_seen={nSeen} test0_shape={teM.get(0).x.shape}"
