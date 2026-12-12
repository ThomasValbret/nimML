## Audit E4 — attention without O(T²) probability storage.
## Compares the production recompute path to a local dense-probability oracle.
import std/math
import nimml
import nimml/nn/layers/attention/dense

proc close(a,b: float64,atol = 1e-5,rtol = 1e-5): bool =
  abs(a-b) <= atol+rtol*max(abs(a),abs(b))

proc same(a,b: Tensor,atol = 1e-5,rtol = 1e-5) =
  doAssert a.shape == b.shape
  let ac = a.contiguous; let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert close(float64(ac.basePtr[i]),float64(bc.basePtr[i]),atol,rtol),
      "mismatch at " & $i & ": " & $ac.basePtr[i] & " vs " & $bc.basePtr[i]

proc values(shape: openArray[int],scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale*sin(float64(i+1)*1.31))

# ---------- Legacy dense-probability oracle (pre-E4 behaviour) ----------
type LegacyAttn = object
  d,heads,kvHeads,dh: int
  causal: bool
  window: int
  ropeBase: float64
  slopes: seq[float64]
  # Flat weights: q/k/v/o W[in,out] then bias[out]
  qw,qb,kw,kb,vw,vb,ow,ob: Tensor
  qSave,kSave,vSave,pSave: Tensor
  active: seq[bool]
  queryShape,memoryShape: seq[int]
  qOffset,kOffset: int

proc fromLayer(l: AttentionLayer): LegacyAttn =
  result.d = l.d; result.heads = l.heads; result.kvHeads = l.kvHeads; result.dh = l.dh
  result.causal = l.causal; result.window = l.window; result.ropeBase = l.ropeBase
  result.slopes = l.slopes
  result.qw = trCopy(l.qProj.params[0]); result.qb = trCopy(l.qProj.params[1])
  result.kw = trCopy(l.kProj.params[0]); result.kb = trCopy(l.kProj.params[1])
  result.vw = trCopy(l.vProj.params[0]); result.vb = trCopy(l.vProj.params[1])
  result.ow = trCopy(l.oProj.params[0]); result.ob = trCopy(l.oProj.params[1])

proc linear(x,w,b: Tensor): Tensor =
  let rows = x.numel div w.shape[0]
  let x2 = x.contiguous.reshape([rows,w.shape[0]])
  let y2 = zeros([rows,w.shape[1]])
  matmul(y2,x2,w)
  for i in 0..<rows:
    for j in 0..<w.shape[1]: y2.basePtr[i*w.shape[1]+j] += b.basePtr[j]
  var sh = x.shape; sh[^1] = w.shape[1]
  y2.reshape(sh)

proc rotaryL(x: Tensor, heads, dh, offset: int, base: float64, inverse = false) =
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

proc allowedL(a: LegacyAttn, i,j,qo,ko: int): bool =
  let q = qo+i; let k = ko+j
  if a.causal and k > q: return false
  if a.window > 0 and q-k >= a.window: return false
  true

proc biasL(a: LegacyAttn, h,i,j,qo,ko: int): float64 =
  if a.slopes.len == 0: return 0
  -a.slopes[h]*float64(abs((qo+i)-(ko+j)))

proc lengthsFull(lengths: openArray[int], bsz,t: int): seq[int] =
  if lengths.len == 0:
    result = newSeq[int](bsz)
    for i in 0..<bsz: result[i] = t
  else:
    result = @lengths

proc legacyForward(a: var LegacyAttn, query, memory: Tensor,
                   qLen: seq[int] = @[], kLen: seq[int] = @[],
                   qo = 0, ko = 0): Tensor =
  var q = linear(query,a.qw,a.qb)
  var k = linear(memory,a.kw,a.kb)
  var v = linear(memory,a.vw,a.vb)
  rotaryL(q,a.heads,a.dh,qo,a.ropeBase)
  rotaryL(k,a.kvHeads,a.dh,ko,a.ropeBase)
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let keyCount = tk; let d = a.d; let dh = a.dh; let kw = a.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  let ql = lengthsFull(qLen,bsz,tq)
  let kl = lengthsFull(kLen,bsz,keyCount)
  let y = zeros([bsz,tq,d])
  let p = zeros([bsz,a.heads,tq,keyCount])
  var active = newSeq[bool](bsz*tq)
  var scores = newSeq[float64](keyCount)
  for b in 0..<bsz:
    for i in 0..<ql[b]:
      for h in 0..<a.heads:
        let kh = h div (a.heads div a.kvHeads)
        let qi = (b*tq+i)*d+h*dh
        var mx = -Inf
        for j in 0..<keyCount:
          scores[j] = -Inf
          if j >= kl[b] or not allowedL(a,i,j,qo,ko): continue
          let ki = (b*tk+j)*kw+kh*dh
          var s = 0.0
          for z in 0..<dh: s += float64(q.basePtr[qi+z])*float64(k.basePtr[ki+z])
          s = s*scale+biasL(a,h,i,j,qo,ko)
          scores[j] = s; mx = max(mx,s)
        if mx == -Inf: continue
        active[b*tq+i] = true
        var denom = 0.0
        for j in 0..<keyCount:
          scores[j] = if scores[j] == -Inf: 0.0 else: exp(scores[j]-mx)
          denom += scores[j]
        for j in 0..<keyCount:
          scores[j] /= denom
          p.basePtr[((b*a.heads+h)*tq+i)*keyCount+j] = Scalar(scores[j])
        for z in 0..<dh:
          var s = 0.0
          for j in 0..<keyCount:
            if scores[j] == 0: continue
            s += scores[j]*float64(v.basePtr[(b*tk+j)*kw+kh*dh+z])
          y.basePtr[qi+z] = Scalar(s)
  result = linear(y,a.ow,a.ob)
  let dd = result.shape[^1]
  for i,on in active:
    if not on:
      for j in 0..<dd: result.basePtr[i*dd+j] = 0
  a.qSave = q; a.kSave = k; a.vSave = v; a.pSave = p
  a.active = active; a.qOffset = qo; a.kOffset = ko
  a.queryShape = query.shape; a.memoryShape = memory.shape

proc legacyBackward(a: var LegacyAttn, gy: Tensor): tuple[dQuery,dMemory:Tensor] =
  ## Mirror of the pre-E4 backward that consumes materialised float32 probs.
  let g = trCopy(gy)
  let dd = g.shape[^1]
  for i,on in a.active:
    if not on:
      for j in 0..<dd: g.basePtr[i*dd+j] = 0
  # oProj: gy @ W^T  (+ ignore bias grad for input path)
  let rows = g.numel div a.ow.shape[1]
  let g2 = g.contiguous.reshape([rows,a.ow.shape[1]])
  let dy2 = zeros([rows,a.ow.shape[0]])
  matmulBA(dy2,g2,a.ow)
  let dy = dy2.reshape(a.qSave.shape)
  let q = a.qSave; let k = a.kSave; let v = a.vSave; let p = a.pSave
  let bsz = q.shape[0]; let tq = q.shape[1]; let tk = k.shape[1]
  let dh = a.dh; let d = a.d; let kw = a.kvHeads*dh
  let scale = 1.0/sqrt(float64(dh))
  let dq = zeros(q.shape); let dk = zeros(k.shape); let dv = zeros(v.shape)
  var dp = newSeq[float64](tk)
  for b in 0..<bsz:
    for h in 0..<a.heads:
      let kh = h div (a.heads div a.kvHeads)
      for i in 0..<tq:
        let qi = (b*tq+i)*d+h*dh
        let pi = ((b*a.heads+h)*tq+i)*tk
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
  rotaryL(dq,a.heads,dh,a.qOffset,a.ropeBase,true)
  rotaryL(dk,a.kvHeads,dh,a.kOffset,a.ropeBase,true)
  # Input grads through projections: dx = d @ W^T
  proc backLinear(din,w: Tensor, inShape: seq[int]): Tensor =
    let dinC = din.contiguous
    let r = dinC.numel div w.shape[1]
    doAssert r * w.shape[1] == dinC.numel
    var flat = empty([r, w.shape[1]])
    flat.copyInto(dinC)
    let dx = zeros([r,w.shape[0]])
    matmulBA(dx,flat,w)
    result = empty(inShape)
    result.copyInto(dx)
  result.dQuery = backLinear(dq,a.qw,a.queryShape)
  result.dMemory = trAdd(backLinear(dk,a.kw,a.memoryShape),
                         backLinear(dv,a.vw,a.memoryShape))

block cache_bytes:
  let train = attentionTrainingCacheBytes(2,128,128,64,2,32)
  let dense = attentionDenseProbBytes(2,2,128,128)
  doAssert train == 2*128*64*4 + 2*(2*128*2*32*4)
  doAssert dense == 2*2*128*128*4
  doAssert dense > train
  # Long context: dense probs dominate.
  let t = 4096
  doAssert attentionDenseProbBytes(1,8,t,t) >
           attentionTrainingCacheBytes(1,t,t,512,8,64)

block no_prob_tensor_retained:
  let a = attention(32,4,2,true,ropeBase=10000.0)
  let x = values([1,64,32],0.15)
  a.training = true
  discard forward(a,x)
  doAssert attentionHoldsTrainingCache(a)
  let qkv = attentionQkvCacheNumel(a)
  let forbidden = a.heads * x.shape[1] * x.shape[1]  # B=1 elements of dense P
  doAssert qkv < forbidden
  # Q is [B,T,d]; K/V are [B,T,kvHeads*dh] (GQA may be narrower than d).
  doAssert qkv == x.numel + 2 * (x.shape[0]*x.shape[1]*a.kvHeads*a.dh)
  discard backward(a,values(x.shape,0.4))
  doAssert not attentionHoldsTrainingCache(a)
  doAssert attentionQkvCacheNumel(a) == 0

block vs_legacy_oracle:
  for cfg in [
    (d:4, heads:2, kv:2, causal:false, window:0, rope:0.0, slopes: newSeq[float64]()),
    (d:4, heads:2, kv:1, causal:true, window:0, rope:10000.0, slopes: newSeq[float64]()),
    (d:4, heads:2, kv:1, causal:true, window:2, rope:0.0, slopes: @[0.1,0.2])
  ]:
    let prod = attention(cfg.d,cfg.heads,cfg.kv,cfg.causal,cfg.window,cfg.rope,cfg.slopes)
    var leg = fromLayer(prod)
    let x = values([2,5,cfg.d],0.25)
    let g = values([2,5,cfg.d],0.55)
    prod.training = true
    let yProd = forward(prod,x)
    let yLeg = legacyForward(leg,x,x)
    same(yProd,yLeg,1e-6,1e-6)
    zeroLayerGrads(prod)
    let gProd = backward(prod,g)
    let gLeg = legacyBackward(leg,g)
    # Recompute keeps f64 probs; legacy stored f32 — allow modest float noise.
    same(gProd,trAdd(gLeg.dQuery,gLeg.dMemory),2e-4,2e-4)

block vs_legacy_cross_masked:
  let prod = attention(4,2,1,true,window=2,slopes= @[0.15,0.25])
  var leg = fromLayer(prod)
  let q = values([1,4,4],0.3)
  let mem = values([1,4,4],0.2)
  let g = values([1,4,4],0.7)
  let yProd = prod.forwardCross(q,mem,@[3],@[4])
  let yLeg = legacyForward(leg,q,mem,@[3],@[4])
  same(yProd,yLeg,1e-6,1e-6)
  zeroLayerGrads(prod)
  let dx = prod.backwardCross(g)
  let lx = legacyBackward(leg,g)
  same(dx.dQuery,lx.dQuery,2e-4,2e-4)
  same(dx.dMemory,lx.dMemory,2e-4,2e-4)

block finite_diff_smoke:
  let a = attention(4,2,1,true,ropeBase=10000.0)
  let x = values([1,3,4])
  a.training = true
  zeroLayerGrads(a)
  let g = values(forward(a,x).shape,0.6)
  let dx = backward(a,g)
  const eps = 0.001'f32
  a.training = false
  for i in 0..<x.numel:
    let v = x.basePtr[i]
    x.basePtr[i] = v+eps
    var acc = 0.0
    let yp = forward(a,x)
    for j in 0..<g.numel: acc += float64(yp.basePtr[j])*float64(g.basePtr[j])
    let plus = acc
    x.basePtr[i] = v-eps
    acc = 0.0
    let ym = forward(a,x)
    for j in 0..<g.numel: acc += float64(ym.basePtr[j])*float64(g.basePtr[j])
    let minus = acc
    x.basePtr[i] = v
    doAssert close(float64(dx.basePtr[i]),(plus-minus)/(2.0*float64(eps)),0.002,0.02)

echo "attention recompute OK"
