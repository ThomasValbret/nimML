## Transforms déterministes (calculés sur le train, appliqués partout).
import std/math
import ../core/[alloc, tensor]
import ./dataset

type
  StandardizeParams* = object
    mean*, std*: Tensor        # shape = [D] (par feature), broadcastable

  MinMaxParams* = object
    lo*, hi*: Tensor

# ------- standardize
proc fitStandardize*(ds: Dataset): StandardizeParams =
  doAssert ds.len > 0
  let (x0, _) = ds.get(0)
  let D = x0.numel
  result.mean = zeros([D])
  result.std = zeros([D])
  for i in 0..<ds.len:
    let (x, _) = ds.get(i)
    for j in 0..<D: result.mean.basePtr[j] += x.basePtr[j]
  for j in 0..<D: result.mean.basePtr[j] /= Scalar(ds.len)
  for i in 0..<ds.len:
    let (x, _) = ds.get(i)
    for j in 0..<D:
      let d = x.basePtr[j] - result.mean.basePtr[j]
      result.std.basePtr[j] += d * d
  for j in 0..<D:
    result.std.basePtr[j] = Scalar(sqrt(float64(result.std.basePtr[j]) / float64(ds.len)))
    if result.std.basePtr[j] < 1e-7'f32: result.std.basePtr[j] = 1.0'f32

proc applyStandardize*(x: Tensor, p: StandardizeParams): Tensor =
  let D = p.mean.numel
  result = empty(x.shape)
  doAssert x.numel mod D == 0
  let n = x.numel div D
  for i in 0..<n:
    for j in 0..<D:
      result.basePtr[i*D + j] = (x.basePtr[i*D + j] - p.mean.basePtr[j]) / p.std.basePtr[j]

# ------- minmax
proc fitMinMax*(ds: Dataset): MinMaxParams =
  let (x0, _) = ds.get(0)
  let D = x0.numel
  result.lo = empty([D])
  result.hi = empty([D])
  for j in 0..<D:
    result.lo.basePtr[j] = Inf
    result.hi.basePtr[j] = -Inf
  for i in 0..<ds.len:
    let (x, _) = ds.get(i)
    for j in 0..<D:
      let v = x.basePtr[j]
      if v < result.lo.basePtr[j]: result.lo.basePtr[j] = v
      if v > result.hi.basePtr[j]: result.hi.basePtr[j] = v
  for j in 0..<D:
    if result.hi.basePtr[j] - result.lo.basePtr[j] < 1e-7'f32:
      result.hi.basePtr[j] = result.lo.basePtr[j] + 1.0'f32

proc applyMinMax*(x: Tensor, p: MinMaxParams): Tensor =
  let D = p.lo.numel
  result = empty(x.shape)
  let n = x.numel div D
  for i in 0..<n:
    for j in 0..<D:
      result.basePtr[i*D + j] =
        (x.basePtr[i*D + j] - p.lo.basePtr[j]) / (p.hi.basePtr[j] - p.lo.basePtr[j])

proc standardizeTransform*(p: StandardizeParams): TransformFn =
  result = proc(x: Tensor): Tensor {.gcsafe.} = applyStandardize(x, p)

proc minMaxTransform*(p: MinMaxParams): TransformFn =
  result = proc(x: Tensor): Tensor {.gcsafe.} = applyMinMax(x, p)
