## Allocation de buffers alignés 64 B (AVX-friendly).
## `Storage[T]` générique ; `Buffer` = `Storage[float32]` (compat F32).
## THP désactivé sur allocShared — backend mmap dédié à qualifier.
## Limite mémoire optionnelle via TLS (ExecutionContext.memoryLimit).
import std/[atomics, posix]
import ./float16

type
  Scalar* = float32
  MemoryAccount* = ref object
    used*: Atomic[int]
    peak*: Atomic[int] ## lifetime high-water mark of accounted reservations
  ThreadMemoryState* = object
    owner*: MemoryAccount
    used*: ptr Atomic[int]
    limit*: int
  StorageObj*[T] = object
    base*: pointer                         ## pointeur brut (à libérer)
    data*: ptr UncheckedArray[T]           ## pointeur aligné
    len*: int
    allocBytes: int                        ## octets bruts (suivi limite ctx)
    memOwner: MemoryAccount
    memAccount: ptr Atomic[int]            ## compteur ctx (nil si hors limite)
  Storage*[T] = ref StorageObj[T]
  MemoryLimitError* = object of CatchableError

const
  DefaultAlign* = 64

## Compteur thread-local pour mesurer les allocations (tests prepareOptimizations).
var gBufferAllocCount {.threadvar.}: int
## All-dtype tensor allocation telemetry; legacy bufferAllocCount remains F32-only.
var gTensorAllocCount {.threadvar.}: int
## Compteur / plafond du contexte d'exécution courant (nil / 0 = désactivé).
var tlMemory {.threadvar.}: ThreadMemoryState

proc resetBufferAllocCount*() =
  gBufferAllocCount = 0

proc bufferAllocCount*(): int =
  gBufferAllocCount

proc resetTensorAllocationCount*() = gTensorAllocCount = 0
proc tensorAllocationCount*(): int = gTensorAllocCount

proc threadMemoryState*(): ThreadMemoryState {.inline.} = tlMemory

proc installThreadMemoryState*(state: ThreadMemoryState) {.inline.} =
  tlMemory = state

proc setThreadMemoryAccount*(used: ptr Atomic[int], limit: int) {.inline.} =
  ## Legacy borrowed account: caller must keep the counter alive.
  tlMemory = ThreadMemoryState(used: used, limit: limit)

proc setThreadMemoryAccount*(owner: MemoryAccount, limit: int) {.inline.} =
  tlMemory = ThreadMemoryState(owner: owner, used: addr owner.used, limit: limit)

proc clearThreadMemoryAccount*() {.inline.} =
  tlMemory = ThreadMemoryState()

proc `=destroy`[T](b: var StorageObj[T]) =
  if b.base != nil:
    if b.allocBytes > 0 and b.memAccount != nil:
      discard b.memAccount[].fetchSub(b.allocBytes)
    deallocShared(b.base)
    b.base = nil
    b.data = nil
    b.allocBytes = 0
    b.memAccount = nil
  b.memOwner = nil

# Nim 2.4 binds a specialization's destructor when the type is first used.
# Declare the concrete aliases *after* the generic destructor, otherwise the
# implicit F32 destructor can be empty (leaked buffers and memory accounting).
type
  Buffer* = Storage[float32]
  BufferObj* = StorageObj[float32]

proc newStorage*[T](n: int, alignment: int = DefaultAlign,
                    zeroed: bool = true; countAllocation = true): Storage[T] =
  when not (T is float32 or T is float64 or T is int64 or T is int32 or T is int8 or T is bool or T is Float16 or T is BFloat16):
    {.error: "unsupported Storage element type".}
  if n < 0 or alignment < sizeof(T) or (alignment and (alignment - 1)) != 0:
    raise newException(ValueError, "taille ou alignement invalide")
  if n > (high(int) - alignment - sizeof(pointer)) div sizeof(T):
    raise newException(ValueError, "allocation excessive")
  if n == 0:
    return Storage[T](base: nil, data: nil, len: 0, allocBytes: 0, memAccount: nil)
  let bytes = n * sizeof(T)
  let total = bytes + alignment + sizeof(pointer)
  var account: ptr Atomic[int] = nil
  if tlMemory.limit > 0 and tlMemory.used != nil:
    account = tlMemory.used
    var prev = account[].load()
    while true:
      if prev > tlMemory.limit - total:
        raise newException(MemoryLimitError,
          "limite mémoire du ExecutionContext dépassée (" & $tlMemory.limit & " octets)")
      if account[].compareExchange(prev, prev + total):
        if tlMemory.owner != nil:
          let reserved = prev + total
          var peak = tlMemory.owner.peak.load()
          while peak < reserved:
            if tlMemory.owner.peak.compareExchange(peak,reserved): break
        break
  let raw = if zeroed: allocShared0(total) else: allocShared(total)
  if raw == nil:
    if account != nil:
      discard account[].fetchSub(total)
    raise newException(OutOfMemDefect, "newStorage: allocation impossible")
  # THP désactivé ici : allocShared ne garantit pas une région mmap dédiée
  # ni une adresse alignée sur une page. Backend mmap optionnel à qualifier.
  let rawAddr = cast[uint](raw)
  let aligned = (rawAddr + uint(alignment)) and not uint(alignment - 1)
  if countAllocation: inc gTensorAllocCount
  when T is float32:
    if countAllocation: inc gBufferAllocCount
  Storage[T](base: raw, data: cast[ptr UncheckedArray[T]](aligned), len: n,
             allocBytes: total, memAccount: account,
             memOwner: (if account != nil: tlMemory.owner else: nil))

proc newBuffer*(n: int, alignment: int = DefaultAlign, zeroed: bool = true): Buffer =
  ## Compat F32 : délègue à `newStorage[float32]`.
  newStorage[float32](n, alignment, zeroed)


proc newScratchBuffer*(n: int): Buffer =
  ## Scoped kernel workspace. Included in memory budget, excluded from the
  ## historical count of tensor-buffer allocations.
  newStorage[float32](n, zeroed = false, countAllocation = false)
