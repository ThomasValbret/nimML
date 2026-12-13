## Paged / ring KV cache for causal decode and prefill (audit P5).
## Pages are allocated lazily; attention still consumes a contiguous materialization
## of the logical key range so dense `core` stays the numerical oracle.
import ../../../core/[alloc, tensor]
import ../../transformer_ops
import ../../attention

type
  KvPage* = object
    keys*, values*: Tensor ## [batch, pageSize, width]

  PagedKVCache* = ref object
    owner*: AttentionLayer
    batch*, capacity*, pageSize*, used*: int
    revision*: uint64
    width: int
    ring*: bool ## when true, overwrite oldest slots once capacity is full
    pages: seq[KvPage]
    ## Ring absolute write cursor (monotone); logical length capped at capacity.
    absPos*: int

proc pageCountFor(capacity, pageSize: int): int =
  (capacity + pageSize - 1) div pageSize

proc newPagedKVCache*(l: AttentionLayer; batch, capacity: int;
                      pageSize = 16; revision = 0'u64;
                      ring = false): PagedKVCache =
  trCheck(l.causal and batch > 0 and capacity > 0 and pageSize > 0,
          "paged cache dimensions")
  trCheck(pageSize <= capacity, "pageSize larger than capacity")
  result = PagedKVCache(
    owner: l, batch: batch, capacity: capacity, pageSize: pageSize,
    revision: revision, width: l.kvHeads * l.dh, ring: ring,
    pages: newSeq[KvPage](pageCountFor(capacity, pageSize)))

proc reset*(c: PagedKVCache, revision: uint64) =
  c.used = 0
  c.absPos = 0
  c.revision = revision
  for i in 0..<c.pages.len:
    c.pages[i].keys = nil
    c.pages[i].values = nil

proc pagesAllocated*(c: PagedKVCache): int =
  for p in c.pages:
    if p.keys != nil: inc result

proc pagedKVStorageBytes*(c: PagedKVCache): int =
  ## Bytes actually held by allocated pages (not the unused capacity).
  let slot = c.batch * c.pageSize * c.width * sizeof(Scalar)
  pagesAllocated(c) * 2 * slot

proc ensurePage(c: PagedKVCache, pageIdx: int) =
  trCheck(pageIdx >= 0 and pageIdx < c.pages.len, "page index")
  if c.pages[pageIdx].keys != nil: return
  c.pages[pageIdx].keys = zeros([c.batch, c.pageSize, c.width])
  c.pages[pageIdx].values = zeros([c.batch, c.pageSize, c.width])

proc logicalIndex(c: PagedKVCache, absIndex: int): int =
  ## Map absolute write index to a slot in [0, capacity).
  if c.ring: absIndex mod c.capacity
  else: absIndex

proc writeSlots(c: PagedKVCache, k, v: Tensor, absStart, tLen: int) =
  ## k,v shape [B, tLen, width]; absStart is the absolute first write index.
  let kw = c.width
  for i in 0..<tLen:
    let slot = logicalIndex(c, absStart + i)
    let pageIdx = slot div c.pageSize
    let off = slot mod c.pageSize
    ensurePage(c, pageIdx)
    for b in 0..<c.batch:
      for j in 0..<kw:
        let dst = (b*c.pageSize + off)*kw + j
        let src = (b*tLen + i)*kw + j
        c.pages[pageIdx].keys.basePtr[dst] = k.basePtr[src]
        c.pages[pageIdx].values.basePtr[dst] = v.basePtr[src]

proc materialize*(c: PagedKVCache, keyCount: int): tuple[k, v: Tensor] =
  ## Contiguous [B, keyCount, width] view of the most recent `keyCount` slots.
  trCheck(keyCount > 0 and keyCount <= c.capacity and keyCount <= c.used,
          "materialize keyCount")
  result.k = empty([c.batch, keyCount, c.width])
  result.v = empty([c.batch, keyCount, c.width])
  let kw = c.width
  # Oldest absolute index among the retained window.
  let absOldest = c.absPos - keyCount
  for i in 0..<keyCount:
    let slot = logicalIndex(c, absOldest + i)
    let pageIdx = slot div c.pageSize
    let off = slot mod c.pageSize
    trCheck(c.pages[pageIdx].keys != nil, "missing page during materialize")
    for b in 0..<c.batch:
      for j in 0..<kw:
        let src = (b*c.pageSize + off)*kw + j
        let dst = (b*keyCount + i)*kw + j
        result.k.basePtr[dst] = c.pages[pageIdx].keys.basePtr[src]
        result.v.basePtr[dst] = c.pages[pageIdx].values.basePtr[src]

proc advanceUsed(c: PagedKVCache, tLen: int) =
  c.absPos += tLen
  if c.ring:
    c.used = min(c.capacity, c.absPos)
  else:
    trCheck(c.absPos <= c.capacity, "paged cache overflow")
    c.used = c.absPos

proc cachedStep*(l: AttentionLayer, x: Tensor, c: PagedKVCache,
                 revision: uint64): Tensor =
  seqShape(x, l.d)
  trCheck(not l.training and l.causal and c != nil and c.owner == l,
          "paged cache requires eval and matching owner")
  trCheck(c.revision == revision and x.shape[0] == c.batch and x.shape[1] == 1,
          "paged cache stale or bad shape")
  if not c.ring:
    trCheck(c.used < c.capacity, "paged cache full")
  let startAbs = c.absPos
  let qo = if c.ring: startAbs else: c.used
  let z = project(l, x, x, qo, qo)
  writeSlots(c, z.k, z.v, startAbs, 1)
  advanceUsed(c, 1)
  let keyCount = c.used
  let kv = materialize(c, keyCount)
  # Query absolute position for causal mask: last logical key index.
  let qAbs = if c.ring: startAbs else: keyCount - 1
  let kAbsBase = qAbs - (keyCount - 1)
  let y = core(l, z.q, kv.k, kv.v, keyCount, [], [], qAbs, kAbsBase)
  result = outProject(l, y.y)
  zeroInactive(result, y.active)

proc cachedPrefill*(l: AttentionLayer, x: Tensor, c: PagedKVCache,
                    revision: uint64): Tensor =
  seqShape(x, l.d)
  let t = x.shape[1]
  trCheck(not l.training and l.causal and c != nil and c.owner == l,
          "paged prefill requires eval and matching owner")
  trCheck(c.revision == revision and t > 0 and x.shape[0] == c.batch,
          "paged prefill stale or bad shape")
  if not c.ring:
    trCheck(c.used + t <= c.capacity, "paged prefill exceeds capacity")
  else:
    trCheck(t <= c.capacity, "prefill longer than ring capacity")
  let startAbs = c.absPos
  let qo = if c.ring: startAbs else: c.used
  let z = project(l, x, x, qo, qo)
  writeSlots(c, z.k, z.v, startAbs, t)
  advanceUsed(c, t)
  let keyCount = c.used
  let kv = materialize(c, keyCount)
  let qAbs = if c.ring: startAbs else: c.used - t
  let kAbsBase = (if c.ring: startAbs + t else: c.used) - keyCount
  let y = core(l, z.q, kv.k, kv.v, keyCount, [], [], qAbs, kAbsBase)
  result = outProject(l, y.y)
  zeroInactive(result, y.active)
