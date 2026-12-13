## SafeTensors — sous-ensemble local de confiance.
## Lecture F32 / F16 / BF16 → tenseurs F32 ; écriture F32 uniquement.
## Bornes strictes sur en-tête, offsets et tailles (M4r) ; pas un parseur
## générique pour fichiers non fiables (pas de mmap / verrou).
import std/[json, tables, os, algorithm, sets]
import ../core/tensor
import ../ops/nn_layers
import ../nn/[transformer_ops, transformer_models]

type
  TensorEntry = object
    name: string
    shape: seq[int]
    first, last: int
    elemSize: int

proc collectTopLevelKeys(raw: string): seq[string] =
  ## Scan d'objet JSON pour clés top-level dupliquées (M4).
  ## Seules les chaînes en position clé à profondeur 1 sont collectées.
  var i = 0
  while i < raw.len and raw[i] in {' ', '\t', '\n', '\r'}: inc i
  trCheck(i < raw.len and raw[i] == '{', "header object brace")
  inc i
  var depth = 1
  var expectKey = true
  var inString = false
  var escape = false
  while i < raw.len and depth > 0:
    let c = raw[i]
    if inString:
      if escape: escape = false
      elif c == '\\': escape = true
      elif c == '"': inString = false
      inc i
      continue
    case c
    of '"':
      if depth == 1 and expectKey:
        inc i
        let start = i
        while i < raw.len:
          if raw[i] == '\\':
            i += 2
            continue
          if raw[i] == '"': break
          inc i
        trCheck(i < raw.len, "unterminated key")
        result.add(raw[start ..< i])
        expectKey = false
        inc i
        continue
      inString = true
    of ':':
      if depth == 1: expectKey = false
    of ',':
      if depth == 1: expectKey = true
    of '{', '[':
      inc depth
      expectKey = depth == 1
    of '}', ']':
      dec depth
      expectKey = depth == 1
    else: discard
    inc i

proc readExact(f: File, n: int): string =
  trCheck(n >= 0, "negative read")
  result = newString(n)
  var pos = 0
  while pos < n:
    let got = f.readBuffer(addr result[pos], n-pos)
    trCheck(got > 0, "truncated file")
    pos += got

proc little(s: string): uint64 =
  trCheck(s.len <= 8, "integer width")
  for i, c in s: result = result or (uint64(ord(c)) shl (8*i))

proc putLittle(f: File, v: uint64, n: int) =
  var b: array[8, char]
  for i in 0..<n: b[i] = char((v shr (8*i)) and 255'u64)
  trCheck(f.writeBuffer(addr b[0], n) == n, "short write")

proc boundedInt(n: JsonNode, limit: int): int =
  trCheck(n.kind == JInt and limit >= 0, "expected bounded integer")
  let v = n.getBiggestInt()
  trCheck(v >= 0 and v <= int64(limit), "integer outside bound")
  int(v)

proc dtypeElemSize(dtype: string): int =
  case dtype
  of "F32": 4
  of "F16", "BF16": 2
  else: 0

proc checkedPayloadBytes(nElems, elemSize: int): int =
  trCheck(nElems >= 0 and elemSize > 0, "payload size args")
  if nElems == 0: return 0
  trCheck(nElems <= high(int) div elemSize, "payload byte overflow")
  nElems * elemSize

proc bitsF16ToF32(h: uint16): float32 =
  ## Conversion IEEE754 binary16 → binary32.
  let sign = uint32(h shr 15) and 1'u32
  let exp = int((h shr 10) and 0x1F)
  let mant = uint32(h and 0x3FF)
  if exp == 0:
    if mant == 0:
      return cast[float32](sign shl 31)
    var m = mant
    var e = -14
    while (m and 0x400'u32) == 0:
      m = m shl 1
      dec e
    m = m and 0x3FF'u32
    let bits = (sign shl 31) or (uint32(e + 127) shl 23) or (m shl 13)
    return cast[float32](bits)
  if exp == 31:
    let bits = (sign shl 31) or (0xFF'u32 shl 23) or (mant shl 13)
    return cast[float32](bits)
  let bits = (sign shl 31) or (uint32(exp - 15 + 127) shl 23) or (mant shl 13)
  cast[float32](bits)

proc bitsBF16ToF32(h: uint16): float32 =
  ## BF16 = 16 bits de poids fort d'un F32.
  cast[float32](uint32(h) shl 16)

proc decodeScalar(dtype: string, raw: string, byteOff: int): float32 =
  case dtype
  of "F32":
    let u = uint32(ord(raw[byteOff])) or (uint32(ord(raw[byteOff+1])) shl 8) or
            (uint32(ord(raw[byteOff+2])) shl 16) or (uint32(ord(raw[byteOff+3])) shl 24)
    cast[float32](u)
  of "F16":
    let u = uint16(ord(raw[byteOff])) or (uint16(ord(raw[byteOff+1])) shl 8)
    bitsF16ToF32(u)
  of "BF16":
    let u = uint16(ord(raw[byteOff])) or (uint16(ord(raw[byteOff+1])) shl 8)
    bitsBF16ToF32(u)
  else:
    trCheck(false, "unsupported dtype decode")
    0'f32

proc loadF32*(path: string, maxBytes = 256*1024*1024,
              maxHeader = 4*1024*1024): Table[string, Tensor] =
  ## Charge un checkpoint SafeTensors en tenseurs F32.
  ## Accepte les dtypes F32, F16 et BF16 (ces derniers convertis en F32).
  let size = getFileSize(path)
  trCheck(maxBytes >= 8 and maxHeader > 0 and size >= 8 and size <= int64(maxBytes),
          "checkpoint size")
  var f: File
  if not open(f, path, fmRead): raise newException(IOError, "open checkpoint")
  try:
    let h = little(readExact(f, 8))
    trCheck(h > 0 and h <= uint64(maxHeader) and h <= uint64(size-8), "header size")
    # Alignement SafeTensors : taille d'en-tête multiple de 8.
    trCheck((h and 7) == 0, "header alignment")
    let headerRaw = readExact(f, int(h))
    var seenKeys = initHashSet[string]()
    for key in collectTopLevelKeys(headerRaw):
      trCheck(not seenKeys.contains(key), "duplicate tensor key: " & key)
      seenKeys.incl(key)
    let header = parseJson(headerRaw)
    trCheck(header.kind == JObject, "header object")
    let bytes = int(size)-8-int(h)
    trCheck(bytes >= 0, "negative payload")
    var entries: seq[TensorEntry]
    var dtypes = initTable[string, string]()
    for name, obj in header.pairs:
      if name == "__metadata__":
        trCheck(obj.kind == JObject, "metadata type")
        for key, value in obj.pairs: trCheck(value.kind == JString, "metadata value")
        continue
      trCheck(name.len > 0 and name.len <= 4096, "tensor name length")
      trCheck(obj.kind == JObject and obj.hasKey("dtype") and obj.hasKey("shape") and
              obj.hasKey("data_offsets") and obj["dtype"].kind == JString,
              "tensor entry fields")
      let dtype = obj["dtype"].getStr()
      let elemSize = dtypeElemSize(dtype)
      trCheck(elemSize > 0, "unsupported dtype: " & dtype)
      let sh = obj["shape"]
      let offsets = obj["data_offsets"]
      trCheck(sh.kind == JArray and sh.len <= 16 and offsets.kind == JArray and
              offsets.len == 2, "shape/offsets")
      var e = TensorEntry(name: name, elemSize: elemSize)
      for dim in sh.items: e.shape.add(boundedInt(dim, high(int)))
      e.first = boundedInt(offsets[0], bytes)
      e.last = boundedInt(offsets[1], bytes)
      trCheck(e.last >= e.first, "reversed offsets")
      let n = numel(e.shape)
      let need = checkedPayloadBytes(n, elemSize)
      trCheck(e.last - e.first == need, "tensor byte count")
      trCheck(need <= bytes, "tensor exceeds payload")
      entries.add(e)
      dtypes[name] = dtype
    trCheck(entries.len <= 100_000, "too many tensors")
    entries.sort(proc(a, b: TensorEntry): int =
      let c = cmp(a.first, b.first)
      if c == 0: cmp(a.last, b.last) else: c)
    var cursor = 0
    for e in entries:
      trCheck(e.first == cursor, "overlap or hole in tensor payload")
      cursor = e.last
    trCheck(cursor == bytes, "unindexed bytes")
    result = initTable[string, Tensor]()
    for e in entries:
      let t = empty(e.shape)
      let raw = readExact(f, e.last - e.first)
      let dtype = dtypes[e.name]
      let es = e.elemSize
      for i in 0..<t.numel:
        t.basePtr[i] = decodeScalar(dtype, raw, i * es)
      result[e.name] = t
    var extra: char
    trCheck(f.readBuffer(addr extra, 1) == 0, "file grew while reading")
  finally: close(f)

proc saveF32*(path: string, tensors: Table[string, Tensor], maxBytes = 256*1024*1024,
              maxHeader = 4*1024*1024) =
  ## Écrit un checkpoint SafeTensors en F32 uniquement.
  trCheck(maxBytes >= 8 and maxHeader > 0, "file budget")
  var names: seq[string]
  for name in tensors.keys:
    trCheck(name.len > 0 and name != "__metadata__", "reserved/empty tensor name")
    trCheck(name.len <= 4096, "tensor name length")
    names.add(name)
  names.sort()
  var header = newJObject()
  var offset = 0
  for name in names:
    let t = tensors[name]
    trCheck(t != nil and t.shape.len <= 16, "invalid tensor")
    let n = t.numel
    trCheck(n <= (maxBytes - offset) div 4, "payload budget")
    let last = offset + n * 4
    header[name] = %*{"dtype": "F32", "shape": t.shape, "data_offsets": [offset, last]}
    offset = last
  var h = $header
  while h.len mod 8 != 0: h.add(' ')
  trCheck(h.len <= maxHeader and h.len <= maxBytes - 8 and
          offset <= maxBytes - 8 - h.len, "file budget")
  var f: File
  if not open(f, path, fmWrite): raise newException(IOError, "create checkpoint")
  try:
    putLittle(f, uint64(h.len), 8)
    trCheck(f.writeBuffer(addr h[0], h.len) == h.len, "short header write")
    for name in names:
      let t = tensors[name].contiguous
      var buf: array[16384, char]
      var k = 0
      for i in 0..<t.numel:
        let u = cast[uint32](t.basePtr[i])
        for j in 0..<4: buf[k+j] = char((u shr (8*j)) and 255'u32)
        k += 4
        if k == buf.len:
          trCheck(f.writeBuffer(addr buf[0], k) == k, "short tensor write")
          k = 0
      if k > 0: trCheck(f.writeBuffer(addr buf[0], k) == k, "short tensor write")
  finally: close(f)

proc layerWeights*(l: Layer): Table[string, Tensor] =
  result = initTable[string, Tensor]()
  for i, p in l.params: result["p" & $i] = p

proc restoreLayerWeights*(l: Layer, tensors: Table[string, Tensor]) =
  trCheck(tensors.len == l.params.len, "parameter count mismatch")
  for i, p in l.params:
    let key = "p" & $i
    trCheck(tensors.hasKey(key) and tensors[key].shape == p.shape, "parameter shape/name")
  # Toutes les formes vérifiées avant toute mutation.
  for i, p in l.params: p.copyInto(tensors["p" & $i])

proc restoreLanguageWeights*(m: LanguageModelLayer, tensors: Table[string, Tensor]) =
  m.weightsChanged()
  restoreLayerWeights(m, tensors)
