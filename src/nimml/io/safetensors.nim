## SafeTensors F32 subset — controlled local checkpoints only.
import std/[json, tables, os, algorithm, sets]
import ../core/tensor
import ../ops/nn_layers
import ../nn/[transformer_ops, transformer_models]

type TensorEntry = object
  name: string
  shape: seq[int]
  first, last: int

proc collectTopLevelKeys(raw: string): seq[string] =
  ## Scan a JSON object header for duplicate top-level keys (M4).
  ## Only strings in key position at depth 1 are collected (not string values).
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

proc loadF32*(path: string, maxBytes = 256*1024*1024,
              maxHeader = 4*1024*1024): Table[string, Tensor] =
  ## F32 subset for controlled local checkpoints; not a hardened untrusted-file parser.
  let size = getFileSize(path)
  trCheck(maxBytes >= 8 and maxHeader > 0 and size >= 8 and size <= int64(maxBytes),
          "checkpoint size")
  var f: File
  if not open(f, path, fmRead): raise newException(IOError, "open checkpoint")
  try:
    let h = little(readExact(f, 8))
    trCheck(h > 0 and h <= uint64(maxHeader) and h <= uint64(size-8), "header size")
    let headerRaw = readExact(f, int(h))
    var seenKeys = initHashSet[string]()
    for key in collectTopLevelKeys(headerRaw):
      trCheck(not seenKeys.contains(key), "duplicate tensor key: " & key)
      seenKeys.incl(key)
    let header = parseJson(headerRaw)
    trCheck(header.kind == JObject, "header object")
    let bytes = int(size)-8-int(h)
    var entries: seq[TensorEntry]
    for name, obj in header.pairs:
      if name == "__metadata__":
        trCheck(obj.kind == JObject, "metadata type")
        for key, value in obj.pairs: trCheck(value.kind == JString, "metadata value")
        continue
      trCheck(obj.kind == JObject and obj.hasKey("dtype") and obj.hasKey("shape") and
              obj.hasKey("data_offsets") and obj["dtype"].kind == JString and
              obj["dtype"].getStr() == "F32", "only F32 supported")
      let sh = obj["shape"]
      let offsets = obj["data_offsets"]
      trCheck(sh.kind == JArray and sh.len <= 16 and offsets.kind == JArray and
              offsets.len == 2, "shape/offsets")
      var e = TensorEntry(name: name)
      for dim in sh.items: e.shape.add(boundedInt(dim, high(int)))
      e.first = boundedInt(offsets[0], bytes)
      e.last = boundedInt(offsets[1], bytes)
      trCheck(e.last >= e.first, "reversed offsets")
      let n = numel(e.shape)
      trCheck(n <= bytes div 4 and e.last-e.first == n*4, "tensor byte count")
      entries.add(e)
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
      # Read once per tensor; total data size bounded before allocation.
      let raw = readExact(f, e.last-e.first)
      for i in 0..<t.numel:
        let k = 4*i
        let u = uint32(ord(raw[k])) or (uint32(ord(raw[k+1])) shl 8) or
                (uint32(ord(raw[k+2])) shl 16) or (uint32(ord(raw[k+3])) shl 24)
        t.basePtr[i] = cast[float32](u)
      result[e.name] = t
    var extra: char
    trCheck(f.readBuffer(addr extra, 1) == 0, "file grew while reading")
  finally: close(f)

proc saveF32*(path: string, tensors: Table[string, Tensor], maxBytes = 256*1024*1024,
              maxHeader = 4*1024*1024) =
  trCheck(maxBytes >= 8 and maxHeader > 0, "file budget")
  var names: seq[string]
  for name in tensors.keys:
    trCheck(name.len > 0 and name != "__metadata__", "reserved/empty tensor name")
    names.add(name)
  names.sort()
  var header = newJObject()
  var offset = 0
  for name in names:
    let t = tensors[name]
    trCheck(t != nil and t.shape.len <= 16, "invalid tensor")
    let n = t.numel
    trCheck(n <= (maxBytes-offset) div 4, "payload budget")
    let last = offset+n*4
    header[name] = %*{"dtype": "F32", "shape": t.shape, "data_offsets": [offset, last]}
    offset = last
  var h = $header
  while h.len mod 8 != 0: h.add(' ')
  trCheck(h.len <= maxHeader and h.len <= maxBytes-8 and
          offset <= maxBytes-8-h.len, "file budget")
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
  # All shapes checked before mutating any weight.
  for i, p in l.params: p.copyInto(tensors["p" & $i])

proc restoreLanguageWeights*(m: LanguageModelLayer, tensors: Table[string, Tensor]) =
  m.weightsChanged()
  restoreLayerWeights(m, tensors)
