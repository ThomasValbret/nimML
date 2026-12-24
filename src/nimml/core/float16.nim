## Portable IEEE binary16 and bfloat16 storage. Explicit conversion only.
## Round-to-nearest, ties-to-even; retain signed zeros, infinities, subnormals.
## NaNs are quieted on narrowing; preserve sign (not payload).
type
  Float16* = distinct uint16
  BFloat16* = distinct uint16

func `==`*(a,b: Float16): bool {.borrow.}
func `==`*(a,b: BFloat16): bool {.borrow.}

func roundShift(x: uint32; shift: int): uint32 {.inline.} =
  let q = x shr shift
  let rem = x and ((1'u32 shl shift)-1'u32)
  let halfway = 1'u32 shl (shift-1)
  q + uint32(rem > halfway or (rem == halfway and (q and 1'u32) != 0))

func toFloat16*(x: float32): Float16 =
  let bits = cast[uint32](x)
  let sign = (bits shr 16) and 0x8000'u32
  let exp = int((bits shr 23) and 0xff'u32)
  let frac = bits and 0x7fffff'u32
  if exp == 255:
    return Float16(uint16(sign or (if frac == 0: 0x7c00'u32 else: 0x7e00'u32)))
  let e = exp - 127
  if e > 15: return Float16(uint16(sign or 0x7c00'u32))
  if e < -25: return Float16(uint16(sign))
  if e < -14:
    return Float16(uint16(sign or roundShift(frac or 0x800000'u32, -e-1)))
  let rounded = (uint32(e+15) shl 10) + roundShift(frac,13)
  Float16(uint16(sign or rounded))

func toBFloat16*(x: float32): BFloat16 =
  let bits = cast[uint32](x)
  if (bits and 0x7fffffff'u32) > 0x7f800000'u32:
    return BFloat16(uint16(((bits shr 16) and 0x8000'u32) or 0x7fc0'u32))
  BFloat16(uint16(roundShift(bits,16)))

func toFloat32*(x: Float16): float32 =
  let h = uint16(x)
  let sign = uint32(h and 0x8000'u16) shl 16
  let e = int((h shr 10) and 0x1f'u16)
  var frac = uint32(h and 0x3ff'u16)
  if e == 0:
    if frac == 0: return cast[float32](sign)
    var exponent = -14
    while (frac and 0x400'u32) == 0:
      frac = frac shl 1
      dec exponent
    return cast[float32](sign or (uint32(exponent+127) shl 23) or
                         ((frac and 0x3ff'u32) shl 13))
  if e == 31:
    return cast[float32](sign or 0x7f800000'u32 or (frac shl 13))
  cast[float32](sign or (uint32(e+112) shl 23) or (frac shl 13))

func toFloat32*(x: BFloat16): float32 {.inline.} =
  cast[float32](uint32(uint16(x)) shl 16)

func toFloat32*(x: float32): float32 {.inline.} = x

func roundShift64(x: uint64; shift: int): uint64 {.inline.} =
  ## The callers use 42..53 (F16) or 45..53 (BF16).
  let q = x shr shift
  let rem = x and ((1'u64 shl shift)-1'u64)
  let halfway = 1'u64 shl (shift-1)
  q + uint64(rem > halfway or (rem == halfway and (q and 1'u64) != 0))

func narrowBinary64(x: float64; fractionBits, exponentBits, bias: static[int]): uint16 {.inline.} =
  ## Direct integer round-to-nearest-even: binary64 -> target, no F32 transit.
  ## All finite binary64 subnormals round to zero for these two target formats.
  let bits = cast[uint64](x)
  let sign = uint16((bits shr 48) and 0x8000'u64)
  let exponent = int((bits shr 52) and 0x7ff'u64)
  let fraction = bits and 0xfffffffffffff'u64
  const infBits = uint16(((1 shl exponentBits)-1) shl fractionBits)
  const minNormal = 1 - bias
  const maxNormal = ((1 shl exponentBits)-2) - bias
  if exponent == 2047:
    return sign or infBits or (if fraction == 0: 0'u16 else: uint16(1 shl (fractionBits-1)))
  if exponent == 0: return sign
  let e = exponent - 1023
  if e > maxNormal: return sign or infBits
  if e < minNormal - fractionBits - 1: return sign
  let sig = fraction or (1'u64 shl 52)
  if e < minNormal:
    return sign or uint16(roundShift64(sig, 52-fractionBits+minNormal-e))
  # Carry from the rounded significand advances the exponent (possibly Inf).
  let encoded = (uint64(e+bias-1) shl fractionBits) +
                roundShift64(sig,52-fractionBits)
  sign or uint16(encoded)

func toFloat16*(x: float64): Float16 {.inline.} =
  Float16(narrowBinary64(x,10,5,15))

func toBFloat16*(x: float64): BFloat16 {.inline.} =
  BFloat16(narrowBinary64(x,7,8,127))

func toFloat64*(x: Float16): float64 {.inline.} = float64(toFloat32(x))
func toFloat64*(x: BFloat16): float64 {.inline.} = float64(toFloat32(x))
func toFloat64*(x: float32): float64 {.inline.} = float64(x)
func toFloat64*(x: float64): float64 {.inline.} = x

func floatingCast*[T,U](x: T; _: typedesc[U]): U {.inline.} =
  ## Every floating storage pair. Half -> wider is exact for finite inputs.
  ## Binary64 -> half is rounded once; half NaNs have the existing canonical
  ## quiet narrowing contract. Same-type copies preserve every bit.
  when not (T is Float16 or T is BFloat16 or T is float32 or T is float64) or
       not (U is Float16 or U is BFloat16 or U is float32 or U is float64):
    {.error: "floatingCast requires floating storage types".}
  elif T is U: x
  elif U is Float16:
    when T is float64: toFloat16(x)
    else: toFloat16(toFloat32(x))
  elif U is BFloat16:
    when T is float64: toBFloat16(x)
    else: toBFloat16(toFloat32(x))
  elif U is float64: toFloat64(x)
  else:
    when T is float64: float32(x)
    else: toFloat32(x)
