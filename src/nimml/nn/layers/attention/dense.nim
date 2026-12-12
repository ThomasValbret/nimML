## T13 — multi-head / GQA attention, RoPE, ALiBi, KV cache.
import std/math
import ../../../core/[alloc,tensor]
import ../../layer
import ../../transformer_ops

type AttentionLayer* = ref object of Layer
  d*, heads*, kvHeads*, dh*: int
  causal*: bool
  window*: int                 # 0 = full, otherwise causal sliding window
  ropeBase*: float64           # 0 = disabled; else interleaved rotary pairs
  slopes*: seq[float64]        # optional explicit ALiBi slopes, one per query head
  qProj*, kProj*, vProj*, oProj*: SeqLinearLayer
  qSave,kSave,vSave,pSave: Tensor
  active: seq[bool]
  qOffset,kOffset: int

proc attention*(d, heads: int, kvHeads = 0, causal = false,
                window = 0, ropeBase = 0.0,
                slopes: seq[float64] = @[]): AttentionLayer =
  let kh = if kvHeads == 0: heads else: kvHeads
  trCheck(d > 0 and heads > 0 and kh > 0, "attention dimensions")
  trCheck(d mod heads == 0 and heads mod kh == 0, "head divisibility")
  let dh = d div heads
  trCheck(window >= 0 and (window == 0 or causal), "window requires causal")
  trCheck(ropeBase == 0 or (ropeBase > 1 and ropeBase < Inf and dh mod 2 == 0),
          "RoPE requires even head dimension")
  trCheck(slopes.len == 0 or slopes.len == heads, "ALiBi slopes")
  for s in slopes: trCheck(s >= 0 and s < Inf, "invalid ALiBi slope")
  result = AttentionLayer(name: "attention", training: true, d: d,
    heads: heads, kvHeads: kh, dh: dh, causal: causal, window: window,
    ropeBase: ropeBase, slopes: slopes)
  result.qProj = seqLinear(d,d,"q")
  result.kProj = seqLinear(d,kh*dh,"k")
  result.vProj = seqLinear(d,kh*dh,"v")
  result.oProj = seqLinear(d,d,"o")
  for p in [result.qProj,result.kProj,result.vProj,result.oProj]:
    attach(result,p)

proc rotary(x: Tensor, heads, dh, offset: int, base: float64, inverse = false) =
  if base == 0: return
  let t = x.shape[1]; let width = heads*dh
  for b in 0..<x.shape[0]:
    for i in 0..<t:
      for h in 0..<heads:
        for j in countup(0,dh-2,2):
          let angle = float64(offset+i)/pow(base,float64(j)/float64(dh))
          let c = cos(angle)
          let s = if inverse: -sin(angle) else: sin(angle)
          let k = (b*t+i)*width+h*dh+j
          let u = float64(x.basePtr[k]); let v = float64(x.basePtr[k+1])
          x.basePtr[k] = Scalar(u*c-v*s)
          x.basePtr[k+1] = Scalar(u*s+v*c)

proc lengthsOrFull(lengths: openArray[int], bsz,t: int): seq[int] =
  if lengths.len == 0:
    result = newSeq[int](bsz)
    for i in 0..<bsz: result[i] = t
  else:
    trCheck(lengths.len == bsz,"length mask batch mismatch")
    result = @lengths
    for n in result: trCheck(n >= 0 and n <= t,"length outside sequence")

proc allowed(l: AttentionLayer, i,j,qo,ko: int): bool =
  let q = qo+i; let k = ko+j
  if l.causal and k > q: return false
  if l.window > 0 and q-k >= l.window: return false
  true

proc bias(l: AttentionLayer, h,i,j,qo,ko: int): float64 =
  if l.slopes.len == 0: return 0
  -l.slopes[h]*float64(abs((qo+i)-(ko+j)))

proc core(l: AttentionLayer,q,k,v: Tensor, keyCount: int,
          qLen,kLen: openArray[int], qo,ko: int, save: bool):
          tuple[y,p: Tensor,active: seq[bool]] =
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let d = l.d; let dh = l.dh; let kw = l.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  trCheck(keyCount > 0 and keyCount <= tk,"invalid key count")
  let ql = lengthsOrFull(qLen,bsz,tq)
  let kl = lengthsOrFull(kLen,bsz,keyCount)
  result.y = zeros([bsz,tq,d])
  if save: result.p = zeros([bsz,l.heads,tq,keyCount])
  result.active = newSeq[bool](bsz * tq)
  var scores = newSeq[float64](keyCount)
  for b in 0..<bsz:
    for i in 0..<ql[b]:
      for h in 0..<l.heads:
        let kh = h div (l.heads div l.kvHeads)
        let qi = (b*tq+i)*d+h*dh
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
        if mx == -Inf: continue # fully masked row; no NaN
        result.active[b*tq+i] = true
        var denom = 0.0
        for j in 0..<keyCount:
          scores[j] = if scores[j] == -Inf: 0.0 else: exp(scores[j]-mx)
          denom += scores[j]
        for j in 0..<keyCount:
          scores[j] /= denom
          if save:
            result.p.basePtr[((b*l.heads+h)*tq+i)*keyCount+j] = Scalar(scores[j])
        for z in 0..<dh:
          var s = 0.0
          for j in 0..<keyCount:
            if scores[j] == 0: continue
            s += scores[j]*float64(v.basePtr[(b*tk+j)*kw+kh*dh+z])
          result.y.basePtr[qi+z] = Scalar(s)

proc zeroInactive(y: Tensor, active: openArray[bool]) =
  let d = y.shape[^1]
  for i,on in active:
    if not on:
      for j in 0..<d: y.basePtr[i*d+j] = 0

proc project(l: AttentionLayer, query, memory: Tensor, qo,ko: int):
             tuple[q,k,v:Tensor] =
  seqShape(query,l.d); seqShape(memory,l.d)
  trCheck(query.shape[0] == memory.shape[0],"attention batch mismatch")
  trCheck(qo >= 0 and ko >= 0,"negative position")
  for p in [l.qProj,l.kProj,l.vProj,l.oProj]: p.training = l.training
  result.q = forward(l.qProj,query)
  result.k = forward(l.kProj,memory)
  result.v = forward(l.vProj,memory)
  rotary(result.q,l.heads,l.dh,qo,l.ropeBase)
  rotary(result.k,l.kvHeads,l.dh,ko,l.ropeBase)

proc forwardCross*(l: AttentionLayer, query,memory: Tensor,
                   queryLengths: seq[int] = @[], keyLengths: seq[int] = @[],
                   queryOffset = 0, keyOffset = 0): Tensor =
  let z = project(l,query,memory,queryOffset,keyOffset)
  let c = core(l,z.q,z.k,z.v,z.k.shape[1],queryLengths,keyLengths,
               queryOffset,keyOffset,l.training)
  result = forward(l.oProj,c.y)
  zeroInactive(result,c.active)
  l.qSave = if l.training: z.q else: nil
  l.kSave = if l.training: z.k else: nil
  l.vSave = if l.training: z.v else: nil
  l.pSave = c.p
  l.active = if l.training: c.active else: @[]
  l.qOffset = queryOffset
  l.kOffset = keyOffset

proc forwardMasked*(l: AttentionLayer,x: Tensor,lengths: seq[int]): Tensor =
  l.forwardCross(x,x,lengths,lengths)

method forward*(l: AttentionLayer,x: Tensor): Tensor = l.forwardCross(x,x)

proc backwardCross*(l: AttentionLayer,gy: Tensor): tuple[dQuery,dMemory:Tensor] =
  trCheck(l.pSave != nil and l.qSave != nil and gy.shape == l.qSave.shape,
          "attention backward cache")
  let g = trCopy(gy)
  zeroInactive(g,l.active)
  let dy = backward(l.oProj,g)
  let q = l.qSave; let k = l.kSave; let v = l.vSave; let p = l.pSave
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let dh = l.dh; let d = l.d; let kw = l.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  let dq = zeros(q.shape); let dk = zeros(k.shape); let dv = zeros(v.shape)
  var dp = newSeq[float64](tk)
  for b in 0..<bsz:
    for h in 0..<l.heads:
      let kh = h div (l.heads div l.kvHeads)
      for i in 0..<tq:
        let qi = (b*tq+i)*d+h*dh
        let pi = ((b*l.heads+h)*tq+i)*tk
        var weighted = 0.0
        for j in 0..<tk:
          let prob = float64(p.basePtr[pi+j])
          dp[j] = 0
          if prob == 0: continue
          let ki = (b*tk+j)*kw+kh*dh
          for z in 0..<dh:
            let gg = float64(dy.basePtr[qi+z])
            dp[j] += gg*float64(v.basePtr[ki+z])
            dv.basePtr[ki+z] += Scalar(prob*gg)
          weighted += prob*dp[j]
        for j in 0..<tk:
          let prob = float64(p.basePtr[pi+j])
          if prob == 0: continue
          let ds = prob*(dp[j]-weighted)*scale
          let ki = (b*tk+j)*kw+kh*dh
          for z in 0..<dh:
            dq.basePtr[qi+z] += Scalar(ds*float64(k.basePtr[ki+z]))
            dk.basePtr[ki+z] += Scalar(ds*float64(q.basePtr[qi+z]))
  rotary(dq,l.heads,dh,l.qOffset,l.ropeBase,true)
  rotary(dk,l.kvHeads,dh,l.kOffset,l.ropeBase,true)
  result.dQuery = backward(l.qProj,dq)
  result.dMemory = trAdd(backward(l.kProj,dk),backward(l.vProj,dv))
  l.qSave = nil; l.kSave = nil; l.vSave = nil; l.pSave = nil
  l.active = @[]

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

proc cachedStep*(l: AttentionLayer,x: Tensor,c: KVCache,revision: uint64): Tensor =
  seqShape(x,l.d)
  trCheck(not l.training and l.causal and c != nil and c.owner == l,
          "cache requires eval and matching owner")
  trCheck(c.revision == revision and c.used < c.capacity and
          x.shape[0] == c.batch and x.shape[1] == 1,"cache stale/full or bad shape")
  let z = project(l,x,x,c.used,c.used)
  let kw = l.kvHeads*l.dh
  for b in 0..<c.batch:
    for j in 0..<kw:
      let idx = (b*c.capacity+c.used)*kw+j
      c.keys.basePtr[idx] = z.k.basePtr[b*kw+j]
      c.values.basePtr[idx] = z.v.basePtr[b*kw+j]
  # Physical key stride = capacity, logical length = used+1.
  let y = core(l,z.q,c.keys,c.values,c.used+1,[],[],c.used,0,false)
  result = forward(l.oProj,y.y)
  zeroInactive(result,y.active)
  inc c.used
