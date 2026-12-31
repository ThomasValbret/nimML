## SafeTensors — sous-ensemble local de confiance.
## Lecture F32 / F16 / BF16 → tenseurs F32 ; écriture F32 uniquement.
## Bornes strictes sur en-tête, offsets et tailles (M4r) ; pas un parseur
## générique pour fichiers non fiables (pas de mmap / verrou).
import std/[json, tables, os, algorithm, sets, strutils]
import ../core/[tensor, float16]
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

proc decodeScalar(dtype: string, raw: string, byteOff: int): float32 =
  case dtype
  of "F32":
    let u = uint32(ord(raw[byteOff])) or (uint32(ord(raw[byteOff+1])) shl 8) or
            (uint32(ord(raw[byteOff+2])) shl 16) or (uint32(ord(raw[byteOff+3])) shl 24)
    cast[float32](u)
  of "F16":
    let u = uint16(ord(raw[byteOff])) or (uint16(ord(raw[byteOff+1])) shl 8)
    toFloat32(Float16(u))
  of "BF16":
    let u = uint16(ord(raw[byteOff])) or (uint16(ord(raw[byteOff+1])) shl 8)
    toFloat32(BFloat16(u))
  else:
    trCheck(false, "unsupported dtype decode")
    0'f32

proc loadF32Impl(path: string; maxBytes,maxHeader,maxDecodedBytes: int;
                 required,optional: Table[string,seq[int]];
                 strictSchema: bool): Table[string, Tensor] =
  ## Shared parser. Schema validation, when requested, precedes every tensor
  ## allocation; maxDecodedBytes counts decoded F32 tensor payload, not RSS.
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
    if strictSchema:
      trCheck(header.len == seenKeys.len, "duplicate decoded tensor key")
      trCheck(maxDecodedBytes >= 0, "negative decoded payload budget")
    var decodedBytes = 0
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
      if strictSchema:
        trCheck(required.hasKey(name) or optional.hasKey(name),
                "unexpected tensor: " & name)
        let expected = if required.hasKey(name): required[name] else: optional[name]
        trCheck(e.shape == expected, "tensor schema shape: " & name)
        # Check dimensions against remaining F32 payload BEFORE numel/empty.
        var nChecked = 1
        for dim in e.shape:
          if dim == 0: nChecked = 0
        if nChecked != 0:
          for dim in e.shape:
            trCheck(nChecked <= (maxDecodedBytes-decodedBytes) div 4 div dim,
                    "decoded F32 payload exceeds budget")
            nChecked *= dim
        let decoded = checkedPayloadBytes(nChecked,4)
        trCheck(decoded <= maxDecodedBytes-decodedBytes, "decoded F32 payload exceeds budget")
        decodedBytes += decoded
      let n = numel(e.shape)
      let need = checkedPayloadBytes(n, elemSize)
      trCheck(e.last - e.first == need, "tensor byte count")
      trCheck(need <= bytes, "tensor exceeds payload")
      entries.add(e)
      dtypes[name] = dtype
    trCheck(entries.len <= 100_000, "too many tensors")
    if strictSchema:
      for name in required.keys:
        trCheck(dtypes.hasKey(name), "required tensor missing: " & name)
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

proc loadF32*(path: string, maxBytes = 256*1024*1024,
              maxHeader = 4*1024*1024): Table[string, Tensor] =
  ## Existing trusted-local loader; F32/F16/BF16 decoded to F32.
  loadF32Impl(path,maxBytes,maxHeader,high(int),
    initTable[string,seq[int]](),initTable[string,seq[int]](),false)

proc loadF32Checked*(path: string; required,optional: Table[string,seq[int]];
                    maxBytes=256*1024*1024; maxHeader=4*1024*1024;
                    maxDecodedBytes=512*1024*1024): Table[string, Tensor] =
  ## One trusted immutable local SafeTensors file. Reject unexpected,
  ## missing or incorrectly shaped tensors and over-budget decoded F32
  ## payload before allocating tensors. Does not bound all host RSS.
  for name in optional.keys:
    trCheck(not required.hasKey(name), "overlapping required/optional tensor schema")
  loadF32Impl(path,maxBytes,maxHeader,maxDecodedBytes,required,optional,true)

proc loadF32Index*(indexPath: string, maxBytes = 256*1024*1024,
                   maxHeader = 4*1024*1024): Table[string, Tensor] =
  ## Charge un index HuggingFace `*.safetensors.index.json` + ses shards.
  ## `weight_map` : nom de tenseur → nom de fichier shard (relatif au dossier
  ## de l'index). Chaque shard est lu une fois via `loadF32`.
  ## `maxBytes` borne la **somme** des tailles des fichiers shards.
  trCheck(maxBytes >= 8 and maxHeader > 0, "checkpoint budget")
  trCheck(fileExists(indexPath), "index missing: " & indexPath)
  let raw = readFile(indexPath)
  trCheck(raw.len > 0 and raw.len <= maxHeader, "index size")
  let root = parseJson(raw)
  trCheck(root.kind == JObject and root.hasKey("weight_map") and
          root["weight_map"].kind == JObject, "weight_map object")
  if root.hasKey("metadata"):
    trCheck(root["metadata"].kind == JObject, "metadata type")
  let baseDir = parentDir(indexPath)
  var shardOf = initTable[string, string]()
  var shards: seq[string]
  var seenShard = initHashSet[string]()
  for name, node in root["weight_map"].pairs:
    trCheck(name.len > 0 and name.len <= 4096 and node.kind == JString,
            "weight_map entry")
    let shard = node.getStr()
    trCheck(shard.len > 0 and not shard.contains('\0'), "shard name")
    trCheck(not shardOf.hasKey(name), "duplicate tensor in index: " & name)
    shardOf[name] = shard
    if not seenShard.contains(shard):
      seenShard.incl(shard)
      shards.add(shard)
  trCheck(shards.len > 0 and shards.len <= 10_000, "shard count")
  var totalBytes = 0'i64
  for shard in shards:
    let p = baseDir / shard
    trCheck(fileExists(p), "shard missing: " & p)
    let sz = getFileSize(p)
    trCheck(sz >= 8, "shard too small: " & p)
    trCheck(totalBytes <= int64(maxBytes) - sz, "shards exceed maxBytes")
    totalBytes += sz
  result = initTable[string, Tensor]()
  for shard in shards:
    let p = baseDir / shard
    let part = loadF32(p, maxBytes = maxBytes, maxHeader = maxHeader)
    for name, t in part:
      trCheck(shardOf.hasKey(name), "shard tensor not in weight_map: " & name)
      trCheck(shardOf[name] == shard, "tensor mapped to other shard: " & name)
      trCheck(not result.hasKey(name), "duplicate tensor across shards: " & name)
      result[name] = t
  for name, _ in shardOf:
    trCheck(result.hasKey(name), "tensor missing after shards: " & name)

proc loadF32Path*(path: string, maxBytes = 256*1024*1024,
                  maxHeader = 4*1024*1024): Table[string, Tensor] =
  ## Dispatch fichier `.safetensors`, index `*.index.json`, ou répertoire HF.
  trCheck(path.len > 0, "empty path")
  if dirExists(path):
    let single = path / "model.safetensors"
    if fileExists(single):
      return loadF32(single, maxBytes = maxBytes, maxHeader = maxHeader)
    let index = path / "model.safetensors.index.json"
    if fileExists(index):
      return loadF32Index(index, maxBytes = maxBytes, maxHeader = maxHeader)
    var found: seq[string]
    for kind, p in walkDir(path):
      if kind == pcFile and p.endsWith(".safetensors"):
        found.add(p)
    trCheck(found.len == 1,
            "directory needs model.safetensors, index.json, or one .safetensors")
    return loadF32(found[0], maxBytes = maxBytes, maxHeader = maxHeader)
  trCheck(fileExists(path), "path missing: " & path)
  if path.endsWith(".safetensors"):
    return loadF32(path, maxBytes = maxBytes, maxHeader = maxHeader)
  if path.endsWith(".index.json") or path.endsWith("safetensors.index.json"):
    return loadF32Index(path, maxBytes = maxBytes, maxHeader = maxHeader)
  raise newException(ValueError,
    "loadF32Path: expected .safetensors, *.index.json, or directory")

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
