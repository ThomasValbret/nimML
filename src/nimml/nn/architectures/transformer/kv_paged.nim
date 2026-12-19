## Cache KV paginé / ring (audit P5 / M-ATTN).
## L'attention lit les pages directement (softmax online tuilé) sans `materialize`
## dense du contexte. `materialize` reste disponible comme oracle de tests.
import std/math
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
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
    ## Compteur de `materialize` (tests M-ATTN : doit rester 0 sur le chemin chaud).
    materializeCalls*: int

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
  c.materializeCalls = 0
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
  ## Oracle / diagnostic only — not used by cachedStep/Prefill (M-ATTN).
  inc c.materializeCalls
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

proc pageHeadPtrs(c: PagedKVCache; absIndex, b, kh, dh: int):
                  tuple[k, v: ptr UncheckedArray[Scalar]] =
  let slot = logicalIndex(c, absIndex)
  let pageIdx = slot div c.pageSize
  let off = slot mod c.pageSize
  trCheck(c.pages[pageIdx].keys != nil, "missing page in direct attention")
  let kw = c.width
  let base = (b * c.pageSize + off) * kw + kh * dh
  result.k = offsetPtr(c.pages[pageIdx].keys.basePtr, base)
  result.v = offsetPtr(c.pages[pageIdx].values.basePtr, base)

proc scoreDotPtrs(q, k: ptr UncheckedArray[Scalar]; dh: int;
                  scale, biasVal: float64): float64 {.inline.} =
  var s = 0.0
  for z in 0..<dh:
    s += float64(q[z]) * float64(k[z])
  s * scale + biasVal

proc coreFromPages*(l: AttentionLayer; q: Tensor; c: PagedKVCache;
                    keyCount: int; qo, ko: int):
                    tuple[y: Tensor, active: seq[bool]] =
  ## Softmax online sur les pages du cache — aucun tenseur K/V dense alloué.
  trCheck(keyCount > 0 and keyCount <= c.used and keyCount <= c.capacity,
          "paged keyCount")
  let bsz = q.shape[0]; let tq = q.shape[1]
  let d = l.d; let dh = l.dh
  let scale = 1.0 / sqrt(float64(dh))
  let absOldest = c.absPos - keyCount
  result.y = zeros([bsz, tq, d])
  result.active = newSeq[bool](bsz * tq)
  if bsz == 0 or tq == 0: return
  let yOut = result.y
  let activePtr = cast[ptr UncheckedArray[bool]](addr result.active[0])
  let tile = max(1, c.pageSize)
  # Cache pages are read-only during this synchronous job. Each head writes
  # its own output slice; only head zero writes the head-independent mask.
  parallelForWork(bsz*tq*l.heads, float64(bsz)*float64(tq)*float64(l.heads)*
                  float64(keyCount)*float64(dh), proc(t0, t1: int) {.gcsafe.} =
    var outAcc = newSeq[float64](dh)
    # Reuse first-pass scores for ordinary page sizes. Bound scratch per job;
    # larger pages retain the historical double-pass path and reduction order.
    var tileScores: array[64, float64]
    for task in t0..<t1:
      let h = task mod l.heads
      let i = (task div l.heads) mod tq
      let b = task div l.heads div tq
      let kh = h div (l.heads div l.kvHeads)
      let qi = (b * tq + i) * d + h * dh
      let qp = offsetPtr(q.basePtr, qi)
      var m = -Inf
      var ell = 0.0
      for z in 0..<dh: outAcc[z] = 0.0
      var saw = false
      template accumulateTiles(reuseScores: static bool) =
        var j0 = 0
        while j0 < keyCount:
          let j1 = min(keyCount, j0 + tile)
          var mTile = -Inf
          for j in j0..<j1:
            if not allowed(l, i, j, qo, ko):
              when reuseScores: tileScores[j-j0] = -Inf
              continue
            let kv = pageHeadPtrs(c, absOldest + j, b, kh, dh)
            let s = scoreDotPtrs(qp, kv.k, dh, scale, bias(l, h, i, j, qo, ko))
            when reuseScores: tileScores[j-j0] = s
            trCheck(s > -Inf and s < Inf, "non-finite paged attention score")
            mTile = max(mTile, s)
          if mTile == -Inf:
            j0 = j1
            continue
          let mNew = max(m, mTile)
          let alpha = if m == -Inf: 0.0 else: exp(m - mNew)
          ell *= alpha
          for z in 0..<dh: outAcc[z] *= alpha
          for j in j0..<j1:
            when reuseScores:
              if tileScores[j-j0] == -Inf: continue
            else:
              if not allowed(l, i, j, qo, ko): continue
            let kv = pageHeadPtrs(c, absOldest + j, b, kh, dh)
            let s = when reuseScores: tileScores[j-j0]
                    else: scoreDotPtrs(qp, kv.k, dh, scale, bias(l, h, i, j, qo, ko))
            let p = exp(s - mNew)
            ell += p
            for z in 0..<dh:
              outAcc[z] += p * float64(kv.v[z])
          m = mNew
          saw = true
          j0 = j1
      if tile <= tileScores.len: accumulateTiles(true)
      else: accumulateTiles(false)
      if not saw or ell == 0.0: continue
      if h == 0: activePtr[b * tq + i] = true
      let inv = 1.0 / ell
      for z in 0..<dh:
        yOut.basePtr[qi + z] = Scalar(outAcc[z] * inv)
  )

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
  # Query absolute position for causal mask: last logical key index.
  let qAbs = if c.ring: startAbs else: keyCount - 1
  let kAbsBase = qAbs - (keyCount - 1)
  let y = coreFromPages(l, z.q, c, keyCount, qAbs, kAbsBase)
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
  let qAbs = if c.ring: startAbs else: c.used - t
  let kAbsBase = (if c.ring: startAbs + t else: c.used) - keyCount
  let y = coreFromPages(l, z.q, c, keyCount, qAbs, kAbsBase)
  result = outProject(l, y.y)
  zeroInactive(result, y.active)

proc cachedStepMaterialized*(l: AttentionLayer, x: Tensor, c: PagedKVCache,
                             revision: uint64): Tensor =
  ## Chemin oracle : materialize + `core` dense (tests de parité uniquement).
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
  let qAbs = if c.ring: startAbs else: keyCount - 1
  let kAbsBase = qAbs - (keyCount - 1)
  let y = core(l, z.q, kv.k, kv.v, keyCount, [], [], qAbs, kAbsBase)
  result = outProject(l, y.y)
  zeroInactive(result, y.active)
