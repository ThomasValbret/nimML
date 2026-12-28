## PCG32 (O'Neill 2014). Ultra-rapide (~1.5 ns/tirage), reproductible,
## état 128 bits. Un Rng par thread pour éviter les contentions.
## Sérialisation JSON (`rngToJson` / `rngFromJson`) alignée checkpoints v1/v2.
import std/[math, times, json, strutils]
import ../core/[alloc, tensor]

type
  RngState* = object
    state*: uint64
    inc*: uint64

  Rng* = ref object
    st*: RngState
    spareGauss*: Scalar
    hasSpareGauss*: bool

const PCG_DEFAULT_MULT = 6364136223846793005'u64
const PCG_INC_DEFAULT = 1442695040888963407'u64

# -------------------------------------------------------------- PCG32 pas
proc nextU32*(r: Rng): uint32 {.inline.} =
  let old = r.st.state
  r.st.state = old * PCG_DEFAULT_MULT + r.st.inc
  let xorshifted = uint32(((old shr 18) xor old) shr 27)
  let rot = uint32(old shr 59)
  (xorshifted shr rot) or (xorshifted shl ((0'u32 - rot) and 31'u32))

# -------------------------------------------------------------- état
proc init*(r: Rng, initState, initSeq: uint64) =
  r.st.state = 0
  r.st.inc = (initSeq shl 1) or 1'u64
  discard r.nextU32()
  r.st.state += initState
  discard r.nextU32()

proc newRng*(seed: uint64): Rng =
  result = Rng(st: RngState(state: 0, inc: PCG_INC_DEFAULT))
  result.init(seed, 54'u64)

proc rngToJson*(r: Rng): JsonNode =
  ## Blob PCG compatible `nimml-train-v1` / `nimml-rng-v1` (uint64 en chaînes).
  %*{
    "state": $r.st.state,
    "inc": $r.st.inc,
    "spareGauss": r.spareGauss,
    "hasSpareGauss": r.hasSpareGauss
  }

proc rngFromJson*(r: Rng, node: JsonNode) =
  ## Restaure l'état in-place (reprise bit à bit).
  if r.isNil or node.isNil or node.kind != JObject:
    raise newException(ValueError, "rngFromJson: RNG et objet JSON requis")
  if not (node.hasKey("state") and node.hasKey("inc") and
          node.hasKey("spareGauss") and node.hasKey("hasSpareGauss")):
    raise newException(ValueError, "rngFromJson: champs state/inc/spareGauss/hasSpareGauss requis")
  if node["state"].kind != JString or node["inc"].kind != JString or
      node["spareGauss"].kind notin {JInt, JFloat} or
      node["hasSpareGauss"].kind != JBool:
    raise newException(ValueError, "rngFromJson: types de champs invalides")
  let state = uint64(parseBiggestUInt(node["state"].getStr()))
  let increment = uint64(parseBiggestUInt(node["inc"].getStr()))
  let spare = Scalar(node["spareGauss"].getFloat())
  let hasSpare = node["hasSpareGauss"].getBool()
  if (increment and 1'u64) == 0 or classify(spare) in {fcNan, fcInf, fcNegInf}:
    raise newException(ValueError, "rngFromJson: état PCG invalide")
  # Commit only after every field has been decoded and validated.
  r.st = RngState(state: state, inc: increment)
  r.spareGauss = spare
  r.hasSpareGauss = hasSpare

proc nextF32*(r: Rng): Scalar {.inline.} =
  ## uniforme [0, 1)
  Scalar(nextU32(r) shr 8) * (1.0'f32 / 16777216.0'f32)

proc uniform*(r: Rng, lo, hi: float): Scalar {.inline.} =
  Scalar(lo) + (Scalar(hi) - Scalar(lo)) * nextF32(r)

proc normal*(r: Rng): Scalar =
  ## Box-Muller, conserve le second tirage.
  if r.hasSpareGauss:
    r.hasSpareGauss = false
    return r.spareGauss
  var u1 = nextF32(r)
  let u2 = nextF32(r)
  if u1 < 1e-7'f32: u1 = 1e-7'f32
  let mag = sqrt(-2.0'f32 * Scalar(ln(float64(u1))))
  let z0 = mag * Scalar(cos(2.0 * PI * float64(u2)))
  let z1 = mag * Scalar(sin(2.0 * PI * float64(u2)))
  r.spareGauss = z1
  r.hasSpareGauss = true
  z0

proc nextBounded*(r: Rng, n: uint32): uint32 {.inline.} =
  ## Uniforme sur [0, n) sans biais modulo (rejection sampling).
  if n == 0: raise newException(ValueError, "nextBounded: n == 0")
  if n == 1: return 0
  # Lemire-style threshold: reject values in the incomplete residue class.
  let threshold = (0'u32 - n) mod n
  var x = nextU32(r)
  while x < threshold:
    x = nextU32(r)
  x mod n

# -------------------------------------------------------------- shuffle
proc shuffle*(r: Rng, s: var seq[int]) =
  ## Fisher-Yates : mélange uniforme O(n).
  for i in countdown(s.len - 1, 1):
    let j = int(nextBounded(r, uint32(i + 1)))
    swap(s[i], s[j])

proc choice*(r: Rng, n: int): int {.inline.} =
  if n <= 0: raise newException(ValueError, "choice: n must be positive")
  int(nextBounded(r, uint32(n)))

# -------------------------------------------------------------- global thread-local
var seedOverride {.threadvar.}: uint64
var haveSeedOverride {.threadvar.}: bool
var tlRng {.threadvar.}: Rng

proc currentThreadId(): uint64 =
  when compileOption("threads"):
    uint64(getThreadId())
  else:
    0'u64

proc setGlobalSeed*(seed: uint64) =
  ## Force la graine utilisée par `globalRng()` dans le thread courant.
  ## Les autres threads doivent recevoir leur propre graine explicitement.
  seedOverride = seed
  haveSeedOverride = true
  if not tlRng.isNil: tlRng = nil

proc globalRng*(): Rng =
  ## RNG thread-local. Seedé par `setGlobalSeed` ou par (horloge + threadId).
  if tlRng.isNil:
    let base = if haveSeedOverride: seedOverride
               else:
                 let t = getTime()
                 (uint64(t.toUnix) * 1_000_000_000'u64 + uint64(t.nanosecond)) xor
                   (currentThreadId() shl 32)
    tlRng = newRng(base)
  tlRng

template withIsolatedGlobalRng*(seed: uint64; body: untyped): untyped =
  ## A temporary legacy thread-local RNG stream. Neither the old RNG object
  ## nor its lazy-initialization policy is changed, even on exceptions.
  block:
    let savedRng = tlRng
    let savedSeed = seedOverride
    let savedHasSeed = haveSeedOverride
    setGlobalSeed(seed)
    try:
      body
    finally:
      tlRng = savedRng
      seedOverride = savedSeed
      haveSeedOverride = savedHasSeed

# -------------------------------------------------------------- tenseurs
proc normalInto*(r: Rng, t: Tensor, mean = 0.0, std = 1.0) =
  let n = t.numel
  let p = t.basePtr
  let m = Scalar(mean)
  let s = Scalar(std)
  for i in 0..<n:
    p[i] = m + s * r.normal()

proc uniformInto*(r: Rng, t: Tensor, lo = 0.0, hi = 1.0) =
  let n = t.numel
  let p = t.basePtr
  let a = Scalar(lo)
  let b = Scalar(hi)
  for i in 0..<n:
    p[i] = a + (b - a) * r.nextF32()

proc randomNormalInPlace*(t: Tensor, mean = 0.0, std = 1.0) =
  normalInto(globalRng(), t, mean, std)

proc randomUniformInPlace*(t: Tensor, lo = 0.0, hi = 1.0) =
  uniformInto(globalRng(), t, lo, hi)
