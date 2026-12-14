## Allocation de buffers alignés 64 B (AVX-friendly).
## THP désactivé sur allocShared — backend mmap dédié à qualifier.
## Limite mémoire optionnelle via TLS (ExecutionContext.memoryLimit).
import std/[atomics, posix]

type
  Scalar* = float32
  BufferObj* = object
    base*: pointer                         ## pointeur brut (à libérer)
    data*: ptr UncheckedArray[Scalar]      ## pointeur aligné
    len*: int
    allocBytes: int                        ## octets bruts (suivi limite ctx)
    memAccount: ptr Atomic[int]            ## compteur ctx (nil si hors limite)
  Buffer* = ref BufferObj
  MemoryLimitError* = object of CatchableError

const
  DefaultAlign* = 64

## Compteur thread-local pour mesurer les allocations (tests prepareOptimizations).
var gBufferAllocCount {.threadvar.}: int
## Compteur / plafond du contexte d'exécution courant (nil / 0 = désactivé).
var tlMemUsed {.threadvar.}: ptr Atomic[int]
var tlMemLimit {.threadvar.}: int

proc resetBufferAllocCount*() =
  gBufferAllocCount = 0

proc bufferAllocCount*(): int =
  gBufferAllocCount

proc setThreadMemoryAccount*(used: ptr Atomic[int], limit: int) {.inline.} =
  tlMemUsed = used
  tlMemLimit = limit

proc clearThreadMemoryAccount*() {.inline.} =
  tlMemUsed = nil
  tlMemLimit = 0

proc `=destroy`(b: var BufferObj) =
  if b.base != nil:
    if b.allocBytes > 0 and b.memAccount != nil:
      discard b.memAccount[].fetchSub(b.allocBytes)
    deallocShared(b.base)
    b.base = nil
    b.data = nil
    b.allocBytes = 0
    b.memAccount = nil

proc newBuffer*(n: int, alignment: int = DefaultAlign, zeroed: bool = true): Buffer =
  if n < 0 or alignment < sizeof(Scalar) or (alignment and (alignment - 1)) != 0:
    raise newException(ValueError, "taille ou alignement invalide")
  if n > (high(int) - alignment - sizeof(pointer)) div sizeof(Scalar):
    raise newException(ValueError, "allocation excessive")
  if n == 0:
    return Buffer(base: nil, data: nil, len: 0, allocBytes: 0, memAccount: nil)
  let bytes = n * sizeof(Scalar)
  let total = bytes + alignment + sizeof(pointer)
  var account: ptr Atomic[int] = nil
  if tlMemLimit > 0 and tlMemUsed != nil:
    account = tlMemUsed
    let prev = account[].fetchAdd(total)
    if prev + total > tlMemLimit:
      discard account[].fetchSub(total)
      raise newException(MemoryLimitError,
        "limite mémoire du ExecutionContext dépassée (" & $tlMemLimit & " octets)")
  let raw = if zeroed: allocShared0(total) else: allocShared(total)
  if raw == nil:
    if account != nil:
      discard account[].fetchSub(total)
    raise newException(OutOfMemDefect, "newBuffer: allocation impossible")
  # THP désactivé ici : allocShared ne garantit pas une région mmap dédiée
  # ni une adresse alignée sur une page. Backend mmap optionnel à qualifier.
  let rawAddr = cast[uint](raw)
  let aligned = (rawAddr + uint(alignment)) and not uint(alignment - 1)
  inc gBufferAllocCount
  Buffer(base: raw, data: cast[ptr UncheckedArray[Scalar]](aligned), len: n,
         allocBytes: total, memAccount: account)
