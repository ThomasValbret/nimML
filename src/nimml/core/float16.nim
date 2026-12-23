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
