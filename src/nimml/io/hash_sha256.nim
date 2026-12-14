## SHA-256 pur Nim (FIPS 180-4) — zéro dépendance C/OpenSSL.
## Destiné aux empreintes de checkpoints (pas au chemin chaud d'entraînement).
import std/strutils

type
  Sha256Ctx = object
    state: array[8, uint32]
    bitlen: uint64
    buffer: array[64, byte]
    buflen: int

const K: array[64, uint32] = [
  0x428a2f98'u32, 0x71374491'u32, 0xb5c0fbcf'u32, 0xe9b5dba5'u32,
  0x3956c25b'u32, 0x59f111f1'u32, 0x923f82a4'u32, 0xab1c5ed5'u32,
  0xd807aa98'u32, 0x12835b01'u32, 0x243185be'u32, 0x550c7dc3'u32,
  0x72be5d74'u32, 0x80deb1fe'u32, 0x9bdc06a7'u32, 0xc19bf174'u32,
  0xe49b69c1'u32, 0xefbe4786'u32, 0x0fc19dc6'u32, 0x240ca1cc'u32,
  0x2de92c6f'u32, 0x4a7484aa'u32, 0x5cb0a9dc'u32, 0x76f988da'u32,
  0x983e5152'u32, 0xa831c66d'u32, 0xb00327c8'u32, 0xbf597fc7'u32,
  0xc6e00bf3'u32, 0xd5a79147'u32, 0x06ca6351'u32, 0x14292967'u32,
  0x27b70a85'u32, 0x2e1b2138'u32, 0x4d2c6dfc'u32, 0x53380d13'u32,
  0x650a7354'u32, 0x766a0abb'u32, 0x81c2c92e'u32, 0x92722c85'u32,
  0xa2bfe8a1'u32, 0xa81a664b'u32, 0xc24b8b70'u32, 0xc76c51a3'u32,
  0xd192e819'u32, 0xd6990624'u32, 0xf40e3585'u32, 0x106aa070'u32,
  0x19a4c116'u32, 0x1e376c08'u32, 0x2748774c'u32, 0x34b0bcb5'u32,
  0x391c0cb3'u32, 0x4ed8aa4a'u32, 0x5b9cca4f'u32, 0x682e6ff3'u32,
  0x748f82ee'u32, 0x78a5636f'u32, 0x84c87814'u32, 0x8cc70208'u32,
  0x90befffa'u32, 0xa4506ceb'u32, 0xbef9a3f7'u32, 0xc67178f2'u32
]

proc rotr(x: uint32, n: int): uint32 {.inline.} =
  (x shr n) or (x shl (32 - n))

proc transform(ctx: var Sha256Ctx, data: openArray[byte]) =
  var m: array[64, uint32]
  for i in 0..<16:
    let j = i * 4
    m[i] = (uint32(data[j]) shl 24) or (uint32(data[j+1]) shl 16) or
           (uint32(data[j+2]) shl 8) or uint32(data[j+3])
  for i in 16..<64:
    let s0 = rotr(m[i-15], 7) xor rotr(m[i-15], 18) xor (m[i-15] shr 3)
    let s1 = rotr(m[i-2], 17) xor rotr(m[i-2], 19) xor (m[i-2] shr 10)
    m[i] = m[i-16] + s0 + m[i-7] + s1
  var a = ctx.state[0]
  var b = ctx.state[1]
  var c = ctx.state[2]
  var d = ctx.state[3]
  var e = ctx.state[4]
  var f = ctx.state[5]
  var g = ctx.state[6]
  var h = ctx.state[7]
  for i in 0..<64:
    let S1 = rotr(e, 6) xor rotr(e, 11) xor rotr(e, 25)
    let ch = (e and f) xor ((not e) and g)
    let t1 = h + S1 + ch + K[i] + m[i]
    let S0 = rotr(a, 2) xor rotr(a, 13) xor rotr(a, 22)
    let maj = (a and b) xor (a and c) xor (b and c)
    let t2 = S0 + maj
    h = g
    g = f
    f = e
    e = d + t1
    d = c
    c = b
    b = a
    a = t1 + t2
  ctx.state[0] += a
  ctx.state[1] += b
  ctx.state[2] += c
  ctx.state[3] += d
  ctx.state[4] += e
  ctx.state[5] += f
  ctx.state[6] += g
  ctx.state[7] += h

proc initSha256(): Sha256Ctx =
  result.state = [
    0x6a09e667'u32, 0xbb67ae85'u32, 0x3c6ef372'u32, 0xa54ff53a'u32,
    0x510e527f'u32, 0x9b05688c'u32, 0x1f83d9ab'u32, 0x5be0cd19'u32
  ]

proc update(ctx: var Sha256Ctx, data: openArray[byte]) =
  var i = 0
  while i < data.len:
    let n = min(64 - ctx.buflen, data.len - i)
    for j in 0..<n:
      ctx.buffer[ctx.buflen + j] = data[i + j]
    ctx.buflen += n
    i += n
    if ctx.buflen == 64:
      transform(ctx, ctx.buffer)
      ctx.bitlen += 512
      ctx.buflen = 0

proc finalize(ctx: var Sha256Ctx): array[32, byte] =
  var bitlen = ctx.bitlen + uint64(ctx.buflen) * 8
  ctx.buffer[ctx.buflen] = 0x80
  inc ctx.buflen
  if ctx.buflen > 56:
    while ctx.buflen < 64:
      ctx.buffer[ctx.buflen] = 0
      inc ctx.buflen
    transform(ctx, ctx.buffer)
    ctx.buflen = 0
  while ctx.buflen < 56:
    ctx.buffer[ctx.buflen] = 0
    inc ctx.buflen
  for i in countdown(7, 0):
    ctx.buffer[56 + (7 - i)] = byte((bitlen shr (i * 8)) and 0xff)
  transform(ctx, ctx.buffer)
  for i in 0..<8:
    result[i*4] = byte((ctx.state[i] shr 24) and 0xff)
    result[i*4+1] = byte((ctx.state[i] shr 16) and 0xff)
    result[i*4+2] = byte((ctx.state[i] shr 8) and 0xff)
    result[i*4+3] = byte(ctx.state[i] and 0xff)

proc toHex*(digest: openArray[byte]): string =
  result = newStringOfCap(digest.len * 2)
  for b in digest:
    result.add(toHex(int(b), 2).toLowerAscii)

proc sha256*(data: openArray[byte]): string =
  var ctx = initSha256()
  update(ctx, data)
  toHex(finalize(ctx))

proc sha256*(s: string): string =
  var bytes = newSeq[byte](s.len)
  for i, c in s: bytes[i] = byte(ord(c))
  sha256(bytes)

proc sha256File*(path: string): string =
  ## Hash un fichier par blocs (évite de tout charger en mémoire).
  var f: File
  if not open(f, path, fmRead):
    raise newException(IOError, "sha256File: open " & path)
  try:
    var ctx = initSha256()
    var buf: array[64 * 1024, byte]
    while true:
      let n = f.readBuffer(addr buf[0], buf.len)
      if n <= 0: break
      update(ctx, buf.toOpenArray(0, n - 1))
    result = toHex(finalize(ctx))
  finally:
    close(f)
