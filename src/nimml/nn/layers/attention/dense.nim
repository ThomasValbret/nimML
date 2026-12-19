## Multi-head / GQA attention, RoPE, ALiBi, KV cache.
## Training keeps Q/K/V (O(B·T·D)) and recomputes attention weights in backward;
## the dense B·H·Tq·Tk probability tensor is never materialised (audit E4).
## Noyau dense (softmax par ligne) ou online tuilé (E4r) via `AttentionKernel`.
## RoPE / NTK / YaRN : voir `nn/layers/rope.nim`.
import std/[math, sets]
import ../../../core/[alloc,tensor]
import ../../../parallel/pool
import ../../layer
import ../../transformer_ops
import ../rope
export rope

type
  AttentionKernel* = enum
    akDense  ## Softmax dense par requête (oracle / défaut).
    akOnline ## Softmax en flux par tuiles (`online.nim`).

  AttentionLayer* = ref object of Layer
    d*, heads*, kvHeads*, dh*: int
    causal*: bool
    window*: int                 # 0 = full, otherwise causal sliding window
    rope*: RopeConfig            ## Config RoPE (base 0 = désactivé).
    ropeBase*: float64           ## Miroir de `rope.base` (compat API).
    slopes*: seq[float64]        # optional explicit ALiBi slopes, one per query head
    kernel*: AttentionKernel     ## Sélection du noyau d'attention (défaut dense).
    tileSize*: int               ## Taille de tuile pour `akOnline` (0 → défaut module).
    qProj*, kProj*, vProj*, oProj*: SeqLinearLayer
    ## Optional INT4/INT8 overlays for eval (set via backend/quantization).
    qQuant*, kQuant*, vQuant*, oQuant*: Layer
    qSave,kSave,vSave: Tensor
    active: seq[bool]
    qLens,kLens: seq[int]
    keyCount: int
    qOffset,kOffset: int

  ## Hook enregistré par `online.nim` pour éviter un import circulaire.
  AttentionOnlineCore* = proc(l: AttentionLayer; q, k, v: Tensor; keyCount: int;
    qLen, kLen: openArray[int]; qo, ko: int; tileSize: int):
    tuple[y: Tensor, active: seq[bool]] {.nimcall.}

var gOnlineCore*: AttentionOnlineCore

proc resolveRope(ropeBase: float64; rope: RopeConfig): RopeConfig =
  if rope.base != 0.0:
    if ropeBase != 0.0:
      trCheck(abs(rope.base - ropeBase) < 1e-12, "ropeBase et rope.base incohérents")
    return rope
  if ropeBase != 0.0: return ropeConfig(ropeBase)
  ropeDisabled()

proc attention*(d, heads: int, kvHeads = 0, causal = false,
                window = 0, ropeBase = 0.0,
                slopes: seq[float64] = @[],
                kernel = akDense, tileSize = 0,
                rope = ropeDisabled()): AttentionLayer =
  let kh = if kvHeads == 0: heads else: kvHeads
  trCheck(d > 0 and heads > 0 and kh > 0, "attention dimensions")
  trCheck(d mod heads == 0 and heads mod kh == 0, "head divisibility")
  let dh = d div heads
  trCheck(window >= 0 and (window == 0 or causal), "window requires causal")
  let ropeCfg = resolveRope(ropeBase, rope)
  validateRopeHeadDim(ropeCfg, dh)
  trCheck(slopes.len == 0 or slopes.len == heads, "ALiBi slopes")
  for s in slopes: trCheck(s >= 0 and s < Inf, "invalid ALiBi slope")
  trCheck(tileSize >= 0, "tileSize")
  if kernel == akOnline:
    trCheck(gOnlineCore != nil,
            "akOnline requires import of nn/layers/attention/online")
  result = AttentionLayer(name: "attention", training: true, d: d,
    heads: heads, kvHeads: kh, dh: dh, causal: causal, window: window,
    rope: ropeCfg, ropeBase: ropeCfg.base, slopes: slopes, kernel: kernel,
    tileSize: tileSize)
  result.qProj = seqLinear(d,d,"q")
  result.kProj = seqLinear(d,kh*dh,"k")
  result.vProj = seqLinear(d,kh*dh,"v")
  result.oProj = seqLinear(d,d,"o")
  for p in [result.qProj,result.kProj,result.vProj,result.oProj]:
    attach(result,p)

proc setRope*(l: AttentionLayer; cfg: RopeConfig) =
  ## Remplace la config RoPE sans reconstruire les projections.
  validateRopeHeadDim(cfg, l.dh)
  l.rope = cfg
  l.ropeBase = cfg.base

proc setAttentionKernel*(l: AttentionLayer; kernel: AttentionKernel;
                         tileSize = -1) =
  ## Change le noyau sans reconstruire la couche (API existante préservée).
  if kernel == akOnline:
    trCheck(gOnlineCore != nil,
            "akOnline requires import of nn/layers/attention/online")
  l.kernel = kernel
  if tileSize >= 0: l.tileSize = tileSize

proc attentionTrainingCacheBytes*(bsz, tq, tk, d, kvHeads, dh: int): int =
  ## Peak activation bytes retained for a training backward (Q/K/V only).
  ## Does not include the O(B·H·Tq·Tk) probability tensor (never allocated).
  trCheck(bsz > 0 and tq > 0 and tk > 0 and d > 0 and kvHeads > 0 and dh > 0,
          "cache size dimensions")
  let qBytes = bsz * tq * d * sizeof(Scalar)
  let kvBytes = bsz * tk * kvHeads * dh * sizeof(Scalar)
  qBytes + 2 * kvBytes

proc attentionDenseProbBytes*(bsz, heads, tq, keyCount: int): int =
  ## Bytes the legacy dense probability tensor would have used (for tests/docs).
  trCheck(bsz > 0 and heads > 0 and tq > 0 and keyCount > 0, "prob size")
  bsz * heads * tq * keyCount * sizeof(Scalar)

proc attentionHoldsTrainingCache*(l: AttentionLayer): bool {.inline.} =
  l.qSave != nil and l.kSave != nil and l.vSave != nil

proc attentionQkvCacheNumel*(l: AttentionLayer): int =
  ## Total elements retained for recompute backward (Q+K+V); 0 if empty.
  if not attentionHoldsTrainingCache(l): return 0
  l.qSave.numel + l.kSave.numel + l.vSave.numel

proc lengthsOrFull*(lengths: openArray[int], bsz,t: int): seq[int] =
  if lengths.len == 0:
    result = newSeq[int](bsz)
    for i in 0..<bsz: result[i] = t
  else:
    trCheck(lengths.len == bsz,"length mask batch mismatch")
    result = @lengths
    for n in result: trCheck(n >= 0 and n <= t,"length outside sequence")

proc allowed*(l: AttentionLayer, i,j,qo,ko: int): bool =
  let q = qo+i; let k = ko+j
  if l.causal and k > q: return false
  if l.window > 0 and q-k >= l.window: return false
  true

proc bias*(l: AttentionLayer, h,i,j,qo,ko: int): float64 =
  if l.slopes.len == 0: return 0
  -l.slopes[h]*float64(abs((qo+i)-(ko+j)))

proc rowProbs*(l: AttentionLayer, q, k: Tensor, b, i, h, keyCount, tk, qo, ko: int,
              ql, kl: openArray[int], scores: var seq[float64]): bool =
  ## Softmax attention weights for one (batch, query, head) into `scores`.
  ## Returns false when the row is fully masked (scores left unspecified).
  let d = l.d; let dh = l.dh; let kw = l.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  let kh = h div (l.heads div l.kvHeads)
  let qi = (b*q.shape[1]+i)*d+h*dh
  var mx = -Inf
  for j in 0..<keyCount:
    scores[j] = -Inf
    if j >= kl[b] or not allowed(l,i,j,qo,ko): continue
    let ki = (b*tk+j)*kw+kh*dh
    var s = 0.0
    for z in 0..<dh:
      s += float64(q.basePtr[qi+z])*float64(k.basePtr[ki+z])
    s = s*scale+bias(l,h,i,j,qo,ko)
    trCheck(s > -Inf and s < Inf,"non-finite attention score")
    scores[j] = s
    mx = max(mx,s)
  if mx == -Inf: return false
  var denom = 0.0
  for j in 0..<keyCount:
    scores[j] = if scores[j] == -Inf: 0.0 else: exp(scores[j]-mx)
    denom += scores[j]
  for j in 0..<keyCount: scores[j] /= denom
  true

proc coreDense*(l: AttentionLayer,q,k,v: Tensor, keyCount: int,
                qLen,kLen: openArray[int], qo,ko: int):
                tuple[y: Tensor, active: seq[bool]] =
  ## Softmax dense par requête (scratch O(keyCount)).
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let d = l.d; let dh = l.dh; let kw = l.kvHeads*dh
  trCheck(keyCount > 0 and keyCount <= tk,"invalid key count")
  let ql = lengthsOrFull(qLen,bsz,tq)
  let kl = lengthsOrFull(kLen,bsz,keyCount)
  result.y = zeros([bsz,tq,d])
  result.active = newSeq[bool](bsz * tq)
  if bsz == 0 or tq == 0: return
  let yOut = result.y
  let activePtr = cast[ptr UncheckedArray[bool]](addr result.active[0])
  # Independent (batch, query, head) output slices. Only head zero writes
  # active: masking does not depend on the head.
  parallelForWork(bsz*tq*l.heads, float64(bsz)*float64(tq)*float64(l.heads)*
                  float64(keyCount)*float64(dh), proc(t0, t1: int) {.gcsafe.} =
    var scores = newSeq[float64](keyCount)
    for task in t0..<t1:
      let h = task mod l.heads
      let i = (task div l.heads) mod tq
      let b = task div l.heads div tq
      if i >= ql[b]: continue
      let kh = h div (l.heads div l.kvHeads)
      let qi = (b*tq+i)*d+h*dh
      if not rowProbs(l,q,k,b,i,h,keyCount,tk,qo,ko,ql,kl,scores):
        continue
      if h == 0: activePtr[b*tq+i] = true
      for z in 0..<dh:
        var s = 0.0
        for j in 0..<keyCount:
          if scores[j] == 0: continue
          s += scores[j]*float64(v.basePtr[(b*tk+j)*kw+kh*dh+z])
        yOut.basePtr[qi+z] = Scalar(s)
  )

proc core*(l: AttentionLayer,q,k,v: Tensor, keyCount: int,
           qLen,kLen: openArray[int], qo,ko: int):
           tuple[y: Tensor, active: seq[bool]] =
  ## Dispatch dense / online selon `l.kernel` (défaut dense = API inchangée).
  if l.kernel == akOnline:
    trCheck(gOnlineCore != nil, "online attention hook not registered")
    return gOnlineCore(l, q, k, v, keyCount, qLen, kLen, qo, ko, l.tileSize)
  coreDense(l, q, k, v, keyCount, qLen, kLen, qo, ko)

proc zeroInactive*(y: Tensor, active: openArray[bool]) =
  let d = y.shape[^1]
  for i,on in active:
    if not on:
      for j in 0..<d: y.basePtr[i*d+j] = 0

proc projForward(floatL: SeqLinearLayer, quantL: Layer, x: Tensor,
                 training: bool): Tensor {.inline.} =
  if quantL != nil:
    trCheck(not training, "quantized attention projections are eval-only")
    quantL.training = false
    return forward(quantL, x)
  floatL.training = training
  forward(floatL, x)

proc project*(l: AttentionLayer, query, memory: Tensor, qo,ko: int):
              tuple[q,k,v:Tensor] =
  seqShape(query,l.d); seqShape(memory,l.d)
  trCheck(query.shape[0] == memory.shape[0],"attention batch mismatch")
  trCheck(qo >= 0 and ko >= 0,"negative position")
  l.oProj.training = l.training
  result.q = projForward(l.qProj, l.qQuant, query, l.training)
  result.k = projForward(l.kProj, l.kQuant, memory, l.training)
  result.v = projForward(l.vProj, l.vQuant, memory, l.training)
  let yarnQ = yarnAttnFactor(l.rope)
  applyRotary(result.q, l.heads, l.dh, qo, l.rope, false, yarnQ)
  applyRotary(result.k, l.kvHeads, l.dh, ko, l.rope, false, 1.0)

proc projectSelfBatch*(l: AttentionLayer; x: Tensor; offsets: openArray[int]):
                       tuple[q,k,v: Tensor] =
  ## Eval-only self-attention Q/K/V: one projection per tensor, per-row RoPE.
  ## All rows have the same T, but may be at different absolute positions.
  seqShape(x,l.d)
  trCheck(not l.training and x.shape[0] == offsets.len, "batched attention eval/shape")
  for off in offsets:
    trCheck(off >= 0 and off <= high(int)-x.shape[1], "invalid batch position")
  l.oProj.training = false
  result.q = projForward(l.qProj, l.qQuant, x, false)
  result.k = projForward(l.kProj, l.kQuant, x, false)
  result.v = projForward(l.vProj, l.vQuant, x, false)
  if l.rope.base != 0.0:
    let yarnQ = yarnAttnFactor(l.rope)
    for b, off in offsets:
      applyRotary(result.q.slice(0,b,b+1), l.heads, l.dh, off, l.rope, false, yarnQ)
      applyRotary(result.k.slice(0,b,b+1), l.kvHeads, l.dh, off, l.rope, false, 1.0)

proc outProject*(l: AttentionLayer, y: Tensor): Tensor =
  if l.oQuant != nil:
    trCheck(not l.training, "quantized attention projections are eval-only")
    l.oQuant.training = false
    return forward(l.oQuant, y)
  l.oProj.training = l.training
  forward(l.oProj, y)

proc attentionUsesQuant*(l: AttentionLayer): bool {.inline.} =
  l.qQuant != nil or l.kQuant != nil or l.vQuant != nil or l.oQuant != nil

proc clearTrainingCache(l: AttentionLayer) =
  l.qSave = nil; l.kSave = nil; l.vSave = nil
  l.active = @[]; l.qLens = @[]; l.kLens = @[]
  l.keyCount = 0

proc clearAttentionTrainState*(l: AttentionLayer) =
  ## Vide les caches Q/K/V retenus (freeze compact / eval).
  if l != nil: clearTrainingCache(l)


proc forwardCross*(l: AttentionLayer, query,memory: Tensor,
                   queryLengths: seq[int] = @[], keyLengths: seq[int] = @[],
                   queryOffset = 0, keyOffset = 0): Tensor =
  let z = project(l,query,memory,queryOffset,keyOffset)
  let keyCount = z.k.shape[1]
  let c = core(l,z.q,z.k,z.v,keyCount,queryLengths,keyLengths,
               queryOffset,keyOffset)
  result = outProject(l, c.y)
  zeroInactive(result, c.active)
  if l.training:
    trCheck(not attentionUsesQuant(l), "quantized attention cannot train")
    l.qSave = z.q
    l.kSave = z.k
    l.vSave = z.v
    l.active = c.active
    l.qLens = lengthsOrFull(queryLengths, query.shape[0], query.shape[1])
    l.kLens = lengthsOrFull(keyLengths, memory.shape[0], keyCount)
    l.keyCount = keyCount
    l.qOffset = queryOffset
    l.kOffset = keyOffset
  else:
    clearTrainingCache(l)

proc forwardMasked*(l: AttentionLayer,x: Tensor,lengths: seq[int]): Tensor =
  l.forwardCross(x,x,lengths,lengths)

method forward*(l: AttentionLayer,x: Tensor): Tensor = l.forwardCross(x,x)

proc backwardCross*(l: AttentionLayer,gy: Tensor): tuple[dQuery,dMemory:Tensor] =
  trCheck(l.qSave != nil and l.kSave != nil and l.vSave != nil and
          l.keyCount > 0 and gy.shape == l.qSave.shape,
          "attention backward cache")
  let g = trCopy(gy)
  zeroInactive(g,l.active)
  let dy = backward(l.oProj,g)
  let q = l.qSave; let k = l.kSave; let v = l.vSave
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let dh = l.dh; let d = l.d; let kw = l.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  let keyCount = l.keyCount
  let ql = l.qLens; let kl = l.kLens
  let dq = zeros(q.shape); let dk = zeros(k.shape); let dv = zeros(v.shape)
  # All query heads sharing a KV head are processed by one task.
  # This preserves their accumulation order and prevents races in dk/dv.
  let headsPerKv = l.heads div l.kvHeads
  parallelForWork(bsz*l.kvHeads, float64(bsz)*float64(tq)*float64(l.heads)*
                  float64(keyCount)*float64(dh), proc(t0, t1: int) {.gcsafe.} =
    var scores = newSeq[float64](keyCount)
    var dp = newSeq[float64](keyCount)
    for task in t0..<t1:
      let b = task div l.kvHeads
      let kh = task mod l.kvHeads
      for h in kh*headsPerKv..<(kh+1)*headsPerKv:
        for i in 0..<tq:
          if i >= ql[b] or not l.active[b*tq+i]: continue
          if not rowProbs(l,q,k,b,i,h,keyCount,tk,l.qOffset,l.kOffset,ql,kl,scores):
            continue
          let qi = (b*tq+i)*d+h*dh
          var weighted = 0.0
          for j in 0..<keyCount:
            let prob = scores[j]
            dp[j] = 0
            if prob == 0: continue
            let ki = (b*tk+j)*kw+kh*dh
            for z in 0..<dh:
              let gg = float64(dy.basePtr[qi+z])
              dp[j] += gg*float64(v.basePtr[ki+z])
              dv.basePtr[ki+z] += Scalar(prob*gg)
            weighted += prob*dp[j]
          for j in 0..<keyCount:
            let prob = scores[j]
            if prob == 0: continue
            let ds = prob*(dp[j]-weighted)*scale
            let ki = (b*tk+j)*kw+kh*dh
            for z in 0..<dh:
              dq.basePtr[qi+z] += Scalar(ds*float64(k.basePtr[ki+z]))
              dk.basePtr[ki+z] += Scalar(ds*float64(q.basePtr[qi+z]))
  )
  let yarnQ = yarnAttnFactor(l.rope)
  applyRotary(dq, l.heads, dh, l.qOffset, l.rope, true, yarnQ)
  applyRotary(dk, l.kvHeads, dh, l.kOffset, l.rope, true, 1.0)
  result.dQuery = backward(l.qProj,dq)
  result.dMemory = trAdd(backward(l.kProj,dk),backward(l.vProj,dv))
  clearTrainingCache(l)

method backward*(l: AttentionLayer,gy: Tensor): Tensor =
  let g = l.backwardCross(gy)
  trAdd(g.dQuery,g.dMemory)

type KVCache* = ref object
  owner: AttentionLayer
  batch*, capacity*, used*: int
  revision: uint64
  keys,values: Tensor

proc newKVCache*(l: AttentionLayer,batch,capacity: int, revision: uint64): KVCache =
  trCheck(l.causal and batch > 0 and capacity > 0,"causal cache dimensions")
  let width = l.kvHeads*l.dh
  KVCache(owner: l,batch: batch,capacity: capacity,revision: revision,
          keys: zeros([batch,capacity,width]),values: zeros([batch,capacity,width]))

proc reset*(c: KVCache, revision: uint64) =
  c.used = 0
  c.revision = revision

proc kvCacheStorageBytes*(c: KVCache): int =
  ## Contiguous cache footprint (always full capacity × 2 × width).
  if c == nil or c.keys == nil: return 0
  (c.keys.numel + c.values.numel) * sizeof(Scalar)

proc writeKV(c: KVCache, k, v: Tensor, tStart, tLen: int) =
  let kw = k.shape[^1]
  for b in 0..<c.batch:
    for i in 0..<tLen:
      for j in 0..<kw:
        let dst = (b*c.capacity + tStart + i)*kw + j
        let src = (b*tLen + i)*kw + j
        c.keys.basePtr[dst] = k.basePtr[src]
        c.values.basePtr[dst] = v.basePtr[src]

proc cachedStep*(l: AttentionLayer,x: Tensor,c: KVCache,revision: uint64): Tensor =
  seqShape(x,l.d)
  trCheck(not l.training and l.causal and c != nil and c.owner == l,
          "cache requires eval and matching owner")
  trCheck(c.revision == revision and c.used < c.capacity and
          x.shape[0] == c.batch and x.shape[1] == 1,"cache stale/full or bad shape")
  let z = project(l,x,x,c.used,c.used)
  writeKV(c, z.k, z.v, c.used, 1)
  # Physical key stride = capacity, logical length = used+1.
  let y = core(l,z.q,c.keys,c.values,c.used+1,[],[],c.used,0)
  result = outProject(l, y.y)
  zeroInactive(result,y.active)
  inc c.used

proc cachedPrefill*(l: AttentionLayer, x: Tensor, c: KVCache,
                    revision: uint64): Tensor =
  ## Batched prompt fill: project all T tokens once and append to the KV cache.
  seqShape(x, l.d)
  let t = x.shape[1]
  trCheck(not l.training and l.causal and c != nil and c.owner == l,
          "prefill requires eval and matching owner")
  trCheck(c.revision == revision and t > 0 and c.used + t <= c.capacity and
          x.shape[0] == c.batch, "prefill stale/full or bad shape")
  let start = c.used
  let z = project(l, x, x, start, start)
  writeKV(c, z.k, z.v, start, t)
  let keyCount = start + t
  let y = core(l, z.q, c.keys, c.values, keyCount, [], [], start, 0)
  result = outProject(l, y.y)
  zeroInactive(result, y.active)
  c.used = keyCount


proc validateBatchAppend*(l: AttentionLayer; c: KVCache; revision: uint64; count: int) =
  ## Structural/revision validation without mutation or switching training mode.
  trCheck(c != nil and c.owner == l and l.causal and c.revision == revision and
          c.batch == 1 and count > 0 and c.used >= 0 and c.used <= c.capacity and
          count <= c.capacity-c.used, "invalid independent contiguous cache")

proc cachedAppendBatch*(l: AttentionLayer; x: Tensor; caches: openArray[KVCache];
                        revision: uint64): Tensor =
  ## One real QKV and output projection for B independent single-row caches.
  ## Each row appends T tokens, with its own offset and capacity. No KV copies.
  ## The enclosing LM cache transaction invalidates affected caches on failure.
  seqShape(x,l.d)
  let bsz = x.shape[0]; let t = x.shape[1]
  trCheck(not l.training and bsz > 0 and t > 0 and bsz == caches.len,
          "batched contiguous attention eval/shape")
  var seen = initHashSet[pointer]()
  var starts = newSeq[int](bsz)
  var maxKeys = 0
  for b, c in caches:
    validateBatchAppend(l,c,revision,t)
    let id = cast[pointer](c)
    trCheck(id notin seen, "duplicate contiguous cache")
    seen.incl(id)
    starts[b] = c.used
    maxKeys = max(maxKeys,c.used+t)
  if bsz == 1:
    return if t == 1: l.cachedStep(x,caches[0],revision)
           else: l.cachedPrefill(x,caches[0],revision)
  let z = projectSelfBatch(l,x,starts)
  let kw = l.kvHeads*l.dh
  for b, c in caches:
    for i in 0..<t:
      let dst = (starts[b]+i)*kw
      let src = (b*t+i)*kw
      for j in 0..<kw:
        c.keys.basePtr[dst+j] = z.k.basePtr[src+j]
        c.values.basePtr[dst+j] = z.v.basePtr[src+j]
  let y = zeros([bsz,t,l.d])
  var active = newSeq[bool](bsz*t)
  if l.kernel == akOnline:
    # Preserve the selected online kernel and its numerical reduction order.
    # Projections/FFN remain batched; each distinct attention context is read
    # directly, with no dense gather of the K/V history.
    for b, c in caches:
      let row = core(l,z.q.slice(0,b,b+1),c.keys,c.values,starts[b]+t,[],[],starts[b],0)
      for i in 0..<t:
        active[b*t+i] = row.active[i]
        for j in 0..<l.d:
          y.basePtr[(b*t+i)*l.d+j] = row.y.basePtr[i*l.d+j]
  else:
    # Schedule across all (row,query,head), preserving per-row softmax order.
    # Build lightweight Q views on the caller, not from worker threads.
    let cs = @caches
    var qRows = newSeq[Tensor](bsz)
    var totalKeys = 0.0
    for b in 0..<bsz:
      qRows[b] = z.q.slice(0,b,b+1)
      totalKeys += float64(starts[b]+t)
    let activePtr = cast[ptr UncheckedArray[bool]](addr active[0])
    let d = l.d; let dh = l.dh; let nh = l.heads
    parallelForWork(bsz*t*nh,totalKeys*float64(t)*float64(nh)*float64(dh),
      proc(lo,hi: int) {.gcsafe.} =
        var scores = newSeq[float64](maxKeys)
        for task in lo..<hi:
          let h = task mod nh
          let i = (task div nh) mod t
          let b = task div nh div t
          let c = cs[b]
          let kc = starts[b]+t
          let kh = h div (nh div l.kvHeads)
          let qi = (b*t+i)*d+h*dh
          if rowProbs(l,qRows[b],c.keys,0,i,h,kc,c.capacity,starts[b],0,
                      [t],[kc],scores):
            if h == 0: activePtr[b*t+i] = true
            for j in 0..<dh:
              var sum = 0.0
              for k in 0..<kc:
                if scores[k] == 0: continue
                sum += scores[k]*float64(c.values.basePtr[k*kw+kh*dh+j])
              y.basePtr[qi+j] = Scalar(sum)
    )
  result = outProject(l,y)
  zeroInactive(result,active)
  for b,c in caches: c.used = starts[b]+t
