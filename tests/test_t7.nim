import std/[algorithm, sequtils]
import nimml

# ------- reproductibilité
block rng_repro:
  let a = newRng(42)
  let b = newRng(42)
  for _ in 0..<100:
    doAssert a.nextU32() == b.nextU32()
  let c = newRng(43)
  let ua = a.nextU32()
  let uc = c.nextU32()
  doAssert ua != uc

block rng_uniform_range:
  let r = newRng(7)
  for _ in 0..<1000:
    let v = r.nextF32()
    doAssert v >= 0.0'f32 and v < 1.0'f32
    let s = r.uniform(-3.0, 5.0)
    doAssert s >= -3.0'f32 and s < 5.0'f32

block rng_normal_stats:
  let r = newRng(123)
  var s: float64 = 0
  var sq: float64 = 0
  const N = 100_000
  for _ in 0..<N:
    let v = float64(r.normal())
    s += v
    sq += v * v
  let m = s / float64(N)
  let v = sq / float64(N) - m * m
  doAssert abs(m) < 0.02
  doAssert abs(v - 1.0) < 0.05

block shuffle_is_permutation:
  let r = newRng(1)
  var idx = newSeq[int](1000)
  for i in 0..<idx.len: idx[i] = i
  shuffle(r, idx)
  var copy = idx
  copy.sort()
  for i in 0..<idx.len: doAssert copy[i] == i
  doAssert idx != (0..<1000).toSeq

# ------- TensorDataset
block dataset_basics:
  var x = empty([10, 3])
  for i in 0..<10:
    for j in 0..<3: x.basePtr[i*3 + j] = Scalar(i * 10 + j)
  var y = empty([10, 1])
  for i in 0..<10: y.basePtr[i] = Scalar(i)
  let ds = tensorDataset(x, y)
  doAssert ds.len == 10
  let (xi, yi) = ds.get(3)
  doAssert xi.shape == @[3] and yi.shape == @[1]
  doAssert abs(xi.basePtr[0] - 30.0) < 1e-6
  doAssert abs(yi.basePtr[0] - 3.0) < 1e-6

# ------- Subset / split
block subset_split:
  var x = empty([100, 2])
  for i in 0..<100:
    x.basePtr[i*2] = Scalar(i)
    x.basePtr[i*2+1] = Scalar(i)
  let y = zeros([100, 1])
  let ds = tensorDataset(x, y)
  let r = newRng(11)
  let (tr, te) = trainTestSplit(ds, 0.3'f32, r)
  doAssert tr.len == 70 and te.len == 30
  var seen = newSeq[bool](100)
  for i in 0..<tr.len: seen[tr.indices[i]] = true
  for i in 0..<te.len:
    doAssert not seen[te.indices[i]]

# ------- DataLoader
block dataloader_batches:
  var x = empty([25, 4])
  for i in 0..<25:
    for j in 0..<4: x.basePtr[i*4 + j] = Scalar(i)
  var y = empty([25, 1])
  for i in 0..<25: y.basePtr[i] = Scalar(i)
  let ds = tensorDataset(x, y)
  let dl = dataLoader(ds, batchSize = 8, shuffle = false, dropLast = false,
                      rng = newRng(0))
  doAssert dl.numBatches == 4
  var seen: seq[int] = @[]
  var k = 0
  for (xb, yb) in dl.batches():
    inc k
    for i in 0..<xb.shape[0]:
      seen.add(int(yb.basePtr[i]))
  doAssert seen.len == 25
  for i in 0..<25: doAssert seen[i] == i

block dataloader_shuffle:
  let ds = tensorDataset(full([20, 3], 0.0), arange(20).reshape([20, 1]))
  let dl = dataLoader(ds, batchSize = 5, shuffle = true, rng = newRng(99))
  var seen: seq[int] = @[]
  for (_, yb) in dl.batches():
    for i in 0..<yb.shape[0]: seen.add(int(yb.basePtr[i]))
  doAssert seen.len == 20
  doAssert seen != (0..<20).toSeq

block dataloader_droplast:
  let y = arange(10).reshape([10, 1])
  let x = zeros([10, 2])
  let ds = tensorDataset(x, y)
  let dl = dataLoader(ds, batchSize = 4, shuffle = false, dropLast = true)
  doAssert dl.numBatches == 2

# ------- Transforms
block standardize:
  var x = empty([100, 2])
  for i in 0..<100:
    x.basePtr[i*2] = Scalar(i) * 2.0
    x.basePtr[i*2+1] = Scalar(i) * 3.0 - 100.0
  let y = zeros([100, 1])
  let ds = tensorDataset(x, y)
  let p = fitStandardize(ds)
  doAssert abs(p.mean.basePtr[0] - 99.0) < 1e-3
  let xa = applyStandardize(x, p)
  var m: float64 = 0
  for i in 0..<100: m += float64(xa.basePtr[i*2])
  m /= 100.0
  doAssert abs(m) < 1e-3

block global_seed_tensor:
  setGlobalSeed(99)
  var a = empty([32]); a.randomNormalInPlace()
  setGlobalSeed(99)
  var b = empty([32]); b.randomNormalInPlace()
  for i in 0..<32:
    doAssert abs(a.basePtr[i] - b.basePtr[i]) < 1e-7

echo "✔ T7 OK"
