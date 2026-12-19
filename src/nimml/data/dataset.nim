## Interface dataset + implémentations concrètes.
import std/math
import ../core/tensor
import ./rng

type
  Dataset* = ref object of RootObj
    n*: int
    desc*: string

  TensorDataset* = ref object of Dataset
    xs, ys: Tensor

  Subset* = ref object of Dataset
    parent*: Dataset
    indices*: seq[int]

  Concat* = ref object of Dataset
    parts*: seq[Dataset]
    offsets: seq[int]

  TransformFn* = proc(x: Tensor): Tensor {.gcsafe, closure.}

  MappedDataset* = ref object of Dataset
    parent*: Dataset
    fnx*, fny*: TransformFn

method len*(ds: Dataset): int {.base.} = ds.n
method get*(ds: Dataset, i: int): tuple[x, y: Tensor] {.base.} =
  raise newException(ValueError, "get: méthode abstraite")

method copySampleInto*(ds: Dataset, i: int, xDst, yDst: Tensor) {.base.} =
  ## Copie l'échantillon i dans des destinations préallouées (évite alloc batch).
  let (x, y) = ds.get(i)
  xDst.copyInto(x)
  yDst.copyInto(y)

# -------------------------------------------------------- TensorDataset
proc tensorDataset*(x, y: Tensor, desc = ""): TensorDataset =
  doAssert x.shape.len >= 1 and x.shape[0] == y.shape[0]
  TensorDataset(n: x.shape[0], desc: desc, xs: x, ys: y)

method len*(ds: TensorDataset): int = ds.n

method get*(ds: TensorDataset, i: int): tuple[x, y: Tensor] =
  doAssert i >= 0 and i < ds.n
  let xSl = ds.xs.slice(0, i, i + 1)
  let ySl = ds.ys.slice(0, i, i + 1)
  # Vue → copie car les couches consomment shape = per-sample.
  var x = empty(xSl.shape[1..^1])
  x.copyInto(xSl.contiguous)
  var y = empty(ySl.shape[1..^1])
  y.copyInto(ySl.contiguous)
  (x, y)

method copySampleInto*(ds: TensorDataset, i: int, xDst, yDst: Tensor) =
  doAssert i >= 0 and i < ds.n
  let xSl = ds.xs.slice(0, i, i + 1)
  let ySl = ds.ys.slice(0, i, i + 1)
  ## xDst/yDst : formes per-sample ou [1, …] (ligne de batch).
  if xDst.shape == xSl.shape:
    xDst.copyInto(xSl)
  else:
    xDst.copyInto(xSl.contiguous.reshape(xDst.shape))
  if yDst.shape == ySl.shape:
    yDst.copyInto(ySl)
  else:
    yDst.copyInto(ySl.contiguous.reshape(yDst.shape))

# -------------------------------------------------------- Subset
proc subset*(parent: Dataset, indices: seq[int]): Subset =
  for i in indices: doAssert i >= 0 and i < parent.len
  Subset(n: indices.len, parent: parent, indices: indices,
         desc: parent.desc & "[subset]")

method len*(ds: Subset): int = ds.n
method get*(ds: Subset, i: int): tuple[x, y: Tensor] =
  ds.parent.get(ds.indices[i])

method copySampleInto*(ds: Subset, i: int, xDst, yDst: Tensor) =
  ds.parent.copySampleInto(ds.indices[i], xDst, yDst)

# -------------------------------------------------------- Concat
proc concatDatasets*(parts: seq[Dataset]): Concat =
  result = Concat(parts: parts, offsets: newSeq[int](parts.len))
  for i, p in parts:
    result.offsets[i] = result.n
    result.n += p.len
  result.desc = "Concat[" & $parts.len & "]"

method get*(ds: Concat, i: int): tuple[x, y: Tensor] =
  doAssert i >= 0 and i < ds.n
  var k = ds.offsets.len - 1
  while k > 0 and ds.offsets[k] > i: dec k
  ds.parts[k].get(i - ds.offsets[k])

method copySampleInto*(ds: Concat, i: int, xDst, yDst: Tensor) =
  doAssert i >= 0 and i < ds.n
  var k = ds.offsets.len - 1
  while k > 0 and ds.offsets[k] > i: dec k
  ds.parts[k].copySampleInto(i - ds.offsets[k], xDst, yDst)

# -------------------------------------------------------- Mapped
proc mapped*(parent: Dataset, fnx: TransformFn, fny: TransformFn = nil): MappedDataset =
  MappedDataset(n: parent.len, parent: parent, fnx: fnx, fny: fny,
                desc: parent.desc & "[map]")

method len*(ds: MappedDataset): int = ds.n

method get*(ds: MappedDataset, i: int): tuple[x, y: Tensor] =
  result = ds.parent.get(i)
  if not ds.fnx.isNil: result.x = ds.fnx(result.x)
  if not ds.fny.isNil: result.y = ds.fny(result.y)

method copySampleInto*(ds: MappedDataset, i: int, xDst, yDst: Tensor) =
  ## Transformes : chemin get (peut allouer) puis copie.
  let (x, y) = ds.get(i)
  xDst.copyInto(x)
  yDst.copyInto(y)

# -------------------------------------------------------- Split
proc trainTestSplit*(ds: Dataset, testFrac: float32,
                     rng: Rng = nil): tuple[train, test: Subset] =
  if ds==nil or classify(testFrac) in {fcNan,fcInf,fcNegInf} or testFrac<0 or testFrac>1:
    raise newException(ValueError,"trainTestSplit: fraction must be in [0,1]")
  var idx = newSeq[int](ds.len)
  for i in 0..<idx.len: idx[i] = i
  if not rng.isNil: shuffle(rng, idx)
  let nTest = int(float64(ds.len) * float64(testFrac))
  let testI = idx[0 ..< nTest]
  let trainI = idx[nTest .. ^1]
  (subset(ds, trainI), subset(ds, testI))

iterator kFoldSplits*(ds: Dataset,k:int; rng:Rng=nil): tuple[train,test:Subset] =
  ## One balanced partition, optional explicit RNG; every sample is held out
  ## exactly once. Subsets store indices, not copies of sample tensors.
  if ds==nil or k<2 or k>ds.len:
    raise newException(ValueError,"kFoldSplits: expected 2 <= k <= dataset length")
  let n=ds.len
  var idx=newSeq[int](n)
  for i in 0..<n: idx[i]=i
  if rng!=nil: shuffle(rng,idx)
  var start=0
  for fold in 0..<k:
    let count=n div k+(if fold<n mod k: 1 else: 0)
    var train=newSeqOfCap[int](n-count)
    for i in 0..<start: train.add(idx[i])
    for i in start+count..<n: train.add(idx[i])
    yield (subset(ds,train),subset(ds,idx[start..<start+count]))
    start+=count

# -------------------------------------------------------- class counts
proc classCounts*(ds: Dataset): seq[int] =
  var maxC = 0
  for i in 0..<ds.len:
    let (_, y) = ds.get(i)
    for k in 0..<y.numel:
      let c = int(y.basePtr[k])
      if c > maxC: maxC = c
  result = newSeq[int](maxC + 1)
  for i in 0..<ds.len:
    let (_, y) = ds.get(i)
    for k in 0..<y.numel:
      result[int(y.basePtr[k])] += 1
