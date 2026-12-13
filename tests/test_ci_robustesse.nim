## M4r / M6r / M8r — SafeTensors hostile, prefetch DataLoader, stress pool.
import std/[math, os, tables, atomics, cpuinfo, json]
import nimml

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol, $a & " != " & $b

proc writeRawCheckpoint(path, header: string, payload: string) =
  var h = header
  while h.len mod 8 != 0: h.add(' ')
  var f: File
  doAssert open(f, path, fmWrite)
  var lenBuf: array[8, char]
  let hl = uint64(h.len)
  for i in 0..<8: lenBuf[i] = char((hl shr (8 * i)) and 255'u64)
  discard f.writeBuffer(addr lenBuf[0], 8)
  discard f.writeBuffer(addr h[0], h.len)
  if payload.len > 0:
    discard f.writeBuffer(addr payload[0], payload.len)
  close(f)

proc putU16(s: var string, v: uint16) =
  s.add(char(v and 255))
  s.add(char((v shr 8) and 255))

proc putU32(s: var string, v: uint32) =
  for i in 0..<4:
    s.add(char((v shr (8 * i)) and 255))

block safetensorsF16Bf16Roundtrip:
  ## F16 / BF16 lus et convertis en accumulateur F32.
  let dir = getTempDir()
  let pathF16 = dir / "nimml_f16.safetensors"
  let pathBf = dir / "nimml_bf16.safetensors"
  # 1.0f16 = 0x3C00 ; 2.0f16 = 0x4000 ; 0.5f16 = 0x3800
  var payF16 = ""
  putU16(payF16, 0x3C00'u16)
  putU16(payF16, 0x4000'u16)
  putU16(payF16, 0x3800'u16)
  writeRawCheckpoint(pathF16,
    """{"a":{"dtype":"F16","shape":[3],"data_offsets":[0,6]}}""", payF16)
  let t16 = loadF32(pathF16, maxBytes = 4096, maxHeader = 1024)
  doAssert t16["a"].shape == @[3]
  close(t16["a"].basePtr[0], 1.0'f32)
  close(t16["a"].basePtr[1], 2.0'f32)
  close(t16["a"].basePtr[2], 0.5'f32)
  removeFile(pathF16)

  # BF16: bits hauts de F32. 1.0f32=0x3F800000 → 0x3F80 ; 2.0→0x4000
  var payBf = ""
  putU16(payBf, 0x3F80'u16)
  putU16(payBf, 0x4000'u16)
  writeRawCheckpoint(pathBf,
    """{"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}""", payBf)
  let tbf = loadF32(pathBf, maxBytes = 4096, maxHeader = 1024)
  close(tbf["b"].basePtr[0], 1.0'f32)
  close(tbf["b"].basePtr[1], 2.0'f32)
  removeFile(pathBf)

block safetensorsHostileBounds:
  let dir = getTempDir()
  let path = dir / "nimml_hostile.safetensors"

  template expectReject(body: untyped) =
    var rejected = false
    try:
      body
    except ValueError, IOError, JsonParsingError:
      rejected = true
    doAssert rejected

  # Offset hors payload.
  writeRawCheckpoint(path,
    """{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}""",
    "abcd")  # 4 bytes seulement
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  # Trou dans le payload (cursor != first).
  var pay = ""
  putU32(pay, cast[uint32](1.0'f32))
  putU32(pay, cast[uint32](2.0'f32))
  writeRawCheckpoint(path,
    """{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}""", pay)
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  # Chevauchement / ordre (deux tenseurs avec premier offset dupliqué).
  writeRawCheckpoint(path,
    """{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}""",
    pay)
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  # Dtype inconnu.
  writeRawCheckpoint(path,
    """{"a":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}""",
    pay & pay)
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  # En-tête non aligné (taille non multiple de 8) — forcé via write manuel.
  block:
    var f: File
    doAssert open(f, path, fmWrite)
    var lenBuf: array[8, char]
    let hl = 7'u64
    for i in 0..<8: lenBuf[i] = char((hl shr (8 * i)) and 255'u64)
    discard f.writeBuffer(addr lenBuf[0], 8)
    var junk = "1234567"
    discard f.writeBuffer(addr junk[0], 7)
    close(f)
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  # F16 : compte d'octets incohérent (3 éléments annoncés, 4 octets).
  var payBad = ""
  putU16(payBad, 0x3C00'u16)
  putU16(payBad, 0x4000'u16)
  writeRawCheckpoint(path,
    """{"a":{"dtype":"F16","shape":[3],"data_offsets":[0,4]}}""", payBad)
  expectReject: discard loadF32(path, maxBytes = 4096, maxHeader = 1024)

  if fileExists(path): removeFile(path)

block prefetchMatchesSync:
  var X = zeros([16, 2])
  var Y = zeros([16, 1])
  for i in 0..<16:
    X.basePtr[i*2] = Scalar(i)
    X.basePtr[i*2+1] = Scalar(i * 10)
    Y.basePtr[i] = Scalar(i)
  let ds = tensorDataset(X, Y)
  let syncDl = dataLoader(ds, 4, shuffle = true, rng = newRng(123), prefetchDepth = 0)
  let prefDl = dataLoader(ds, 4, shuffle = true, rng = newRng(123), prefetchDepth = 2)
  var syncBatches: seq[seq[float32]]
  for (xb, yb) in syncDl.batches():
    var row: seq[float32]
    for i in 0..<yb.numel: row.add(yb.basePtr[i])
    syncBatches.add(row)
  var prefBatches: seq[seq[float32]]
  for (xb, yb) in prefDl.batches():
    var row: seq[float32]
    for i in 0..<yb.numel: row.add(yb.basePtr[i])
    prefBatches.add(row)
  doAssert syncBatches == prefBatches
  # Deuxième époque + arrêt anticipé (stopPrefetch via finally).
  var n = 0
  prepareEpoch(prefDl)
  try:
    for k in 0..<prefDl.numBatches:
      let (xb, yb) = takeBatch(prefDl, k)
      discard xb; discard yb
      inc n
      if n == 2: break
  finally:
    stopPrefetch(prefDl)
  doAssert n == 2

block prefetchRejectsBadDepth:
  let ds = tensorDataset(ones([4, 1]), zeros([4, 1]))
  var rejected = false
  try: discard dataLoader(ds, 2, prefetchDepth = -1)
  except ValueError: rejected = true
  doAssert rejected
  rejected = false
  try: discard dataLoader(ds, 2, prefetchDepth = 65)
  except ValueError: rejected = true
  doAssert rejected

block poolStressRepeated:
  ## M8r : stress répété du pool (alternative TSan).
  var hits: array[64, Atomic[int]]
  for round in 0..<20:
    let p = newThreadPool()
    for _ in 0..<5:
      parallelForChunks(p, 64, proc(t0, t1: int) {.gcsafe.} =
        for i in t0..<t1: discard hits[i].fetchAdd(1))
    shutdown(p)
  for i in 0..<64:
    doAssert hits[i].load() == 100, $hits[i].load()
  # Cycle de vie du pool défaut.
  for _ in 0..<10:
    parallelForChunks(32, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1: discard)
    shutdownPool()

block isaPublished:
  ## Publication ISA détectée (consommée aussi par la CI M8r).
  let isa = activeIsa()
  let name = cpuIsaName(isa)
  doAssert name in ["scalar", "avx2+fma", "avx512+fma", "neon", "sve"]
  echo "nimml_isa=", name
  echo "nimml_ncpu=", countProcessors()

echo "ci robustesse OK"
