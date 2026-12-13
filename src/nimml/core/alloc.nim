## Allocation de buffers alignés 64 B (AVX-friendly).
## THP désactivé sur allocShared — backend mmap dédié à qualifier.
import std/posix

type
  Scalar* = float32
  BufferObj* = object
    base*: pointer                         ## pointeur brut (à libérer)
    data*: ptr UncheckedArray[Scalar]      ## pointeur aligné
    len*: int
  Buffer* = ref BufferObj

const
  DefaultAlign* = 64

## Compteur thread-local pour mesurer les allocations (tests prepareOptimizations).
var gBufferAllocCount {.threadvar.}: int

proc resetBufferAllocCount*() =
  gBufferAllocCount = 0

proc bufferAllocCount*(): int =
  gBufferAllocCount

proc `=destroy`(b: var BufferObj) =
  if b.base != nil:
    deallocShared(b.base)
    b.base = nil
    b.data = nil

proc newBuffer*(n: int, alignment: int = DefaultAlign, zeroed: bool = true): Buffer =
  if n < 0 or alignment < sizeof(Scalar) or (alignment and (alignment - 1)) != 0:
    raise newException(ValueError, "taille ou alignement invalide")
  if n > (high(int) - alignment - sizeof(pointer)) div sizeof(Scalar):
    raise newException(ValueError, "allocation excessive")
  if n == 0:
    return Buffer(base: nil, data: nil, len: 0)
  let bytes = n * sizeof(Scalar)
  let total = bytes + alignment + sizeof(pointer)
  let raw = if zeroed: allocShared0(total) else: allocShared(total)
  if raw == nil:
    raise newException(OutOfMemDefect, "newBuffer: allocation impossible")
  # THP désactivé ici : allocShared ne garantit pas une région mmap dédiée
  # ni une adresse alignée sur une page. Backend mmap optionnel à qualifier.
  let rawAddr = cast[uint](raw)
  let aligned = (rawAddr + uint(alignment)) and not uint(alignment - 1)
  inc gBufferAllocCount
  Buffer(base: raw, data: cast[ptr UncheckedArray[Scalar]](aligned), len: n)
