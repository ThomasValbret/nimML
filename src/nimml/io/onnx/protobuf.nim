## Codec protobuf wire minimal (sous-ensemble ONNX).
## Pas de réflexion générique : encode/decode champ par champ dans proto_types.
## Wire types : 0 varint, 1 fixed64, 2 length-delimited, 5 fixed32.
import ./error

const
  WireVarint* = 0
  WireFixed64* = 1
  WireLen* = 2
  WireFixed32* = 5

proc checkPos(data: openArray[byte]; pos: int) {.inline.} =
  if pos < 0 or pos > data.len:
    onnxError("protobuf: position out of range")

proc readByte*(data: openArray[byte]; pos: var int): byte =
  checkPos(data, pos)
  if pos >= data.len:
    onnxError("protobuf: unexpected end of input")
  result = data[pos]
  inc pos

proc readVarint*(data: openArray[byte]; pos: var int): uint64 =
  ## Lit un varint unsigned (max 10 octets).
  result = 0
  var shift = 0
  for _ in 0..<10:
    let b = readByte(data, pos)
    result = result or (uint64(b and 0x7f) shl shift)
    if (b and 0x80) == 0:
      return
    shift += 7
  onnxError("protobuf: varint overflow")

proc writeVarint*(buf: var seq[byte]; v: uint64) =
  var x = v
  while x >= 0x80'u64:
    buf.add(byte((x and 0x7f) or 0x80))
    x = x shr 7
  buf.add(byte(x))

proc readFixed32*(data: openArray[byte]; pos: var int): uint32 =
  checkPos(data, pos)
  if pos + 4 > data.len:
    onnxError("protobuf: truncated fixed32")
  result = uint32(data[pos]) or (uint32(data[pos+1]) shl 8) or
           (uint32(data[pos+2]) shl 16) or (uint32(data[pos+3]) shl 24)
  pos += 4

proc writeFixed32*(buf: var seq[byte]; v: uint32) =
  buf.add(byte(v and 0xff))
  buf.add(byte((v shr 8) and 0xff))
  buf.add(byte((v shr 16) and 0xff))
  buf.add(byte((v shr 24) and 0xff))

proc readFixed64*(data: openArray[byte]; pos: var int): uint64 =
  checkPos(data, pos)
  if pos + 8 > data.len:
    onnxError("protobuf: truncated fixed64")
  result = 0
  for i in 0..<8:
    result = result or (uint64(data[pos+i]) shl (8*i))
  pos += 8

proc writeFixed64*(buf: var seq[byte]; v: uint64) =
  for i in 0..<8:
    buf.add(byte((v shr (8*i)) and 0xff))

proc readFloat32*(data: openArray[byte]; pos: var int): float32 =
  var u = readFixed32(data, pos)
  result = cast[float32](u)

proc writeFloat32*(buf: var seq[byte]; v: float32) =
  writeFixed32(buf, cast[uint32](v))

proc readLenBytes*(data: openArray[byte]; pos: var int): seq[byte] =
  let n = int(readVarint(data, pos))
  if n < 0:
    onnxError("protobuf: negative length")
  if pos > data.len - n:
    onnxError("protobuf: truncated length-delimited field")
  result = newSeq[byte](n)
  if n > 0:
    copyMem(addr result[0], unsafeAddr data[pos], n)
  pos += n

proc writeLenBytes*(buf: var seq[byte]; payload: openArray[byte]) =
  writeVarint(buf, uint64(payload.len))
  if payload.len > 0:
    let start = buf.len
    buf.setLen(start + payload.len)
    copyMem(addr buf[start], unsafeAddr payload[0], payload.len)

proc readString*(data: openArray[byte]; pos: var int): string =
  let raw = readLenBytes(data, pos)
  result = newString(raw.len)
  if raw.len > 0:
    copyMem(addr result[0], unsafeAddr raw[0], raw.len)

proc writeString*(buf: var seq[byte]; s: string) =
  writeVarint(buf, uint64(s.len))
  if s.len > 0:
    let start = buf.len
    buf.setLen(start + s.len)
    copyMem(addr buf[start], unsafeAddr s[0], s.len)

proc writeStringField*(buf: var seq[byte]; field: int; s: string) =
  if s.len == 0: return
  writeVarint(buf, uint64((field shl 3) or WireLen))
  writeString(buf, s)

proc writeBytesField*(buf: var seq[byte]; field: int; payload: openArray[byte]) =
  if payload.len == 0: return
  writeVarint(buf, uint64((field shl 3) or WireLen))
  writeLenBytes(buf, payload)

proc writeVarintField*(buf: var seq[byte]; field: int; v: uint64) =
  writeVarint(buf, uint64((field shl 3) or WireVarint))
  writeVarint(buf, v)

proc writeInt64Field*(buf: var seq[byte]; field: int; v: int64) =
  writeVarintField(buf, field, cast[uint64](v))

proc writeFloatField*(buf: var seq[byte]; field: int; v: float32) =
  writeVarint(buf, uint64((field shl 3) or WireFixed32))
  writeFloat32(buf, v)

proc writeMessageField*(buf: var seq[byte]; field: int; payload: openArray[byte]) =
  writeVarint(buf, uint64((field shl 3) or WireLen))
  writeLenBytes(buf, payload)

proc tagField*(tag: uint64): int {.inline.} = int(tag shr 3)
proc tagWire*(tag: uint64): int {.inline.} = int(tag and 7)

proc skipField*(data: openArray[byte]; pos: var int; wire: int) =
  ## Ignore un champ inconnu (forward-compatible).
  case wire
  of WireVarint:
    discard readVarint(data, pos)
  of WireFixed64:
    if pos + 8 > data.len: onnxError("protobuf: skip fixed64 truncated")
    pos += 8
  of WireLen:
    let n = int(readVarint(data, pos))
    if n < 0 or pos > data.len - n:
      onnxError("protobuf: skip length truncated")
    pos += n
  of WireFixed32:
    if pos + 4 > data.len: onnxError("protobuf: skip fixed32 truncated")
    pos += 4
  else:
    onnxError("protobuf: unsupported wire type " & $wire)

proc readTag*(data: openArray[byte]; pos: var int): tuple[field, wire: int] =
  let tag = readVarint(data, pos)
  (tagField(tag), tagWire(tag))
