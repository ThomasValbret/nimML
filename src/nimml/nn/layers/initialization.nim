## Explicit fan layout: dense [in,out], convolution [out,in,kH,kW].
import std/math
import ../../core/[alloc,tensor]
import ../../data/rng

proc parameterFans*(shape: openArray[int]): tuple[fanIn,fanOut:int] =
  for d in shape:
    if d <= 0: raise newException(ValueError,"invalid weight dimension")
  case shape.len
  of 1: (shape[0],shape[0])
  of 2: (shape[0],shape[1])
  of 4: (numel([shape[1],shape[2],shape[3]]),numel([shape[0],shape[2],shape[3]]))
  else: raise newException(ValueError,"unsupported weight layout")

proc paramInit*(shape: openArray[int],mode = "he"): Tensor =
  let (fanIn,fanOut) = parameterFans(shape)
  result = empty(shape)
  case mode
  of "he": result.randomNormalInPlace(0.0,sqrt(2.0/float64(fanIn)))
  of "xavier": result.randomNormalInPlace(0.0,sqrt(2.0/(float64(fanIn)+float64(fanOut))))
  else: result.randomNormalInPlace(0.0,0.01)
