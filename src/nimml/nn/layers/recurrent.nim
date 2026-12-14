## RNN / GRU / LSTM — LayerCtx BPTT caches; scratch GEMM buffers stay on the layer.
## Capsule fusionnée (GEMM Wx/Wh par pas) ; scratch réutilisé après ensureBuffers.
##
## Contrats:
## - Entrée `x` : [B, T, inF] (contigu recommandé).
## - Sortie : dernier état caché [B, hidden].
## - Portes : GEMM entrée + GEMM récurrent couvrant toutes les portes, puis
##   activations / mises à jour fusionnées (SIMD via `ops/simd`).
## - BPTT : caches capturés dans `RecurrentCtx` (un par forwardCtx).
import std/math
import ../../core/[alloc, tensor]
import ../../ops/[gemm, simd, elementwise, linalg]
import ../layer
import ./initialization

type
  RnnKind* = enum
    rkRnn, rkGru, rkLstm

  RecurrentCtx* = ref object of LayerCtx
    ## Caches BPTT capturés (séquences par pas). Indépendant par forwardCtx.
    lastB*, lastT*, capT*: int
    xs*: seq[Tensor]            ## [T] × [B, inF]
    hs*: seq[Tensor]            ## [T+1] × [B, H]
    cs*: seq[Tensor]            ## LSTM : [T+1] × [B, H]
    rSave*, zSave*, nSave*: seq[Tensor]
    iSave*, fSave*, oSave*: seq[Tensor]
    giSave*, ghSave*: seq[Tensor]

  RecurrentLayer* = ref object of Layer
    kind*: RnnKind
    inF*, hidden*, gateCount*: int
    ## Scratch réutilisable (non capturé par Autograd différé).
    poolCtx*: RecurrentCtx      ## recyclage sync forward/backward
    giBuf*, ghBuf*: Tensor
    dGiBuf*, dGhBuf*: Tensor
    dhBuf*, dhPrevBuf*, dcBuf*, dcPrevBuf*: Tensor
    dxBuf*, dFromWhBuf*: Tensor
    xTBuf*, hTBuf*: Tensor
    WxTBuf*, WhTBuf*: Tensor
    dxOutBuf*, outBuf*: Tensor

proc gateCountOf(k: RnnKind): int {.inline.} =
  case k
  of rkRnn: 1
  of rkGru: 3
  of rkLstm: 4

proc initRecurrent(kind: RnnKind, inF, hidden: int, name: string): RecurrentLayer =
  doAssert inF > 0 and hidden > 0
  let g = gateCountOf(kind)
  result = RecurrentLayer(name: name, training: true, kind: kind,
                          inF: inF, hidden: hidden, gateCount: g)
  result.params = @[
    paramInit([inF, g * hidden], "xavier"),
    paramInit([hidden, g * hidden], "xavier"),
    zeros([g * hidden])
  ]
  result.grads = @[
    zeros([inF, g * hidden]),
    zeros([hidden, g * hidden]),
    zeros([g * hidden])
  ]
  result.poolCtx = RecurrentCtx()

proc rnnLayer*(inF, hidden: int, name = "rnn"): RecurrentLayer =
  initRecurrent(rkRnn, inF, hidden, name)

proc gruLayer*(inF, hidden: int, name = "gru"): RecurrentLayer =
  initRecurrent(rkGru, inF, hidden, name)

proc lstmLayer*(inF, hidden: int, name = "lstm"): RecurrentLayer =
  initRecurrent(rkLstm, inF, hidden, name)

proc ensureScratch(l: RecurrentLayer, B: int) =
  let H = l.hidden
  let G = l.gateCount
  if l.giBuf == nil or l.giBuf.shape != @[B, G * H]:
    l.giBuf = zeros([B, G * H])
    l.ghBuf = zeros([B, G * H])
    l.dGiBuf = zeros([B, G * H])
    l.dGhBuf = zeros([B, G * H])
    l.dhBuf = zeros([B, H])
    l.dhPrevBuf = zeros([B, H])
    l.dcBuf = zeros([B, H])
    l.dcPrevBuf = zeros([B, H])
    l.dxBuf = zeros([B, l.inF])
    l.dFromWhBuf = zeros([B, H])
    l.xTBuf = zeros([l.inF, B])
    l.hTBuf = zeros([H, B])
    l.WxTBuf = zeros([G * H, l.inF])
    l.WhTBuf = zeros([G * H, H])
    l.outBuf = zeros([B, H])

proc ensureBpTt(l: RecurrentLayer, c: RecurrentCtx, B, T: int) =
  ## Alloue / étend les caches BPTT sur `c` (pas sur la couche).
  ensureScratch(l, B)
  let H = l.hidden
  let G = l.gateCount
  if c.capT < T or (c.xs.len > 0 and c.xs[0].shape[0] != B):
    c.capT = max(T, c.capT)
    c.xs = newSeq[Tensor](c.capT)
    c.hs = newSeq[Tensor](c.capT + 1)
    c.cs = newSeq[Tensor](c.capT + 1)
    c.rSave = newSeq[Tensor](c.capT)
    c.zSave = newSeq[Tensor](c.capT)
    c.nSave = newSeq[Tensor](c.capT)
    c.iSave = newSeq[Tensor](c.capT)
    c.fSave = newSeq[Tensor](c.capT)
    c.oSave = newSeq[Tensor](c.capT)
    c.giSave = newSeq[Tensor](c.capT)
    c.ghSave = newSeq[Tensor](c.capT)
    for t in 0..<c.capT:
      c.xs[t] = zeros([B, l.inF])
      c.giSave[t] = zeros([B, G * H])
      c.ghSave[t] = zeros([B, G * H])
      c.rSave[t] = zeros([B, H])
      c.zSave[t] = zeros([B, H])
      c.nSave[t] = zeros([B, H])
      c.iSave[t] = zeros([B, H])
      c.fSave[t] = zeros([B, H])
      c.oSave[t] = zeros([B, H])
    for t in 0..c.capT:
      c.hs[t] = zeros([B, H])
      c.cs[t] = zeros([B, H])
  if l.dxOutBuf == nil or l.dxOutBuf.shape != @[B, T, l.inF]:
    l.dxOutBuf = zeros([B, T, l.inF])
  c.lastB = B

proc copyRows(dst, src: Tensor, rows, cols: int) {.inline.} =
  copyMem(dst.basePtr, src.basePtr, rows * cols * sizeof(Scalar))

proc fillTimeContig(dst, x: Tensor; t, B, D, T: int) =
  let src = x.basePtr
  let outp = dst.basePtr
  for b in 0..<B:
    copyMem(offsetPtr(outp, b * D), offsetPtr(src, (b * T + t) * D),
            D * sizeof(Scalar))

proc stepRnn(l: RecurrentLayer, c: RecurrentCtx, t, B: int) =
  let H = l.hidden
  let n = B * H
  addPS(c.giSave[t].basePtr, c.giSave[t].basePtr, c.ghSave[t].basePtr, n)
  tanhPS(c.hs[t + 1].basePtr, c.giSave[t].basePtr, n)

proc stepGru(l: RecurrentLayer, c: RecurrentCtx, t, B: int) =
  let H = l.hidden
  let gi = c.giSave[t].basePtr
  let gh = c.ghSave[t].basePtr
  let r = c.rSave[t].basePtr
  let z = c.zSave[t].basePtr
  let nn = c.nSave[t].basePtr
  let hPrev = c.hs[t].basePtr
  let hOut = c.hs[t + 1].basePtr
  for b in 0..<B:
    let o = b * 3 * H
    let ho = b * H
    addPS(offsetPtr(r, ho), offsetPtr(gi, o), offsetPtr(gh, o), H)
    sigmoidPS(offsetPtr(r, ho), offsetPtr(r, ho), H)
    addPS(offsetPtr(z, ho), offsetPtr(gi, o + H), offsetPtr(gh, o + H), H)
    sigmoidPS(offsetPtr(z, ho), offsetPtr(z, ho), H)
    mulPS(offsetPtr(nn, ho), offsetPtr(r, ho), offsetPtr(gh, o + 2 * H), H)
    addPS(offsetPtr(nn, ho), offsetPtr(gi, o + 2 * H), offsetPtr(nn, ho), H)
    tanhPS(offsetPtr(nn, ho), offsetPtr(nn, ho), H)
    for i in 0..<H:
      let zv = z[ho + i]
      hOut[ho + i] = (1.0'f32 - zv) * nn[ho + i] + zv * hPrev[ho + i]

proc stepLstm(l: RecurrentLayer, c: RecurrentCtx, t, B: int) =
  let H = l.hidden
  let gi = c.giSave[t].basePtr
  let gh = c.ghSave[t].basePtr
  let iG = c.iSave[t].basePtr
  let fG = c.fSave[t].basePtr
  let oG = c.oSave[t].basePtr
  let gG = c.nSave[t].basePtr
  let cPrev = c.cs[t].basePtr
  let cOut = c.cs[t + 1].basePtr
  let hOut = c.hs[t + 1].basePtr
  for b in 0..<B:
    let o = b * 4 * H
    let ho = b * H
    addPS(offsetPtr(iG, ho), offsetPtr(gi, o), offsetPtr(gh, o), H)
    sigmoidPS(offsetPtr(iG, ho), offsetPtr(iG, ho), H)
    addPS(offsetPtr(fG, ho), offsetPtr(gi, o + H), offsetPtr(gh, o + H), H)
    sigmoidPS(offsetPtr(fG, ho), offsetPtr(fG, ho), H)
    addPS(offsetPtr(oG, ho), offsetPtr(gi, o + 2 * H), offsetPtr(gh, o + 2 * H), H)
    sigmoidPS(offsetPtr(oG, ho), offsetPtr(oG, ho), H)
    addPS(offsetPtr(gG, ho), offsetPtr(gi, o + 3 * H), offsetPtr(gh, o + 3 * H), H)
    tanhPS(offsetPtr(gG, ho), offsetPtr(gG, ho), H)
    for i in 0..<H:
      let cN = fG[ho + i] * cPrev[ho + i] + iG[ho + i] * gG[ho + i]
      cOut[ho + i] = cN
      hOut[ho + i] = oG[ho + i] * tanh(cN)

proc forwardGates(l: RecurrentLayer, c: RecurrentCtx, t, B: int) =
  matmul(c.giSave[t], c.xs[t], l.params[0])
  addBiasRows(c.giSave[t], l.params[2])
  matmul(c.ghSave[t], c.hs[t], l.params[1])
  case l.kind
  of rkRnn: stepRnn(l, c, t, B)
  of rkGru: stepGru(l, c, t, B)
  of rkLstm: stepLstm(l, c, t, B)

proc forwardRecurrentInto(l: RecurrentLayer, c: RecurrentCtx, x: Tensor): Tensor =
  doAssert x != nil and x.shape.len == 3 and x.shape[2] == l.inF
  let B = x.shape[0]
  let T = x.shape[1]
  doAssert B > 0 and T > 0
  let xc = if x.isContiguous: x else: x.contiguous
  ensureBpTt(l, c, B, T)
  c.lastT = T
  c.hs[0].fill(0.0)
  if l.kind == rkLstm:
    c.cs[0].fill(0.0)
  for t in 0..<T:
    fillTimeContig(c.xs[t], xc, t, B, l.inF, T)
    forwardGates(l, c, t, B)
  copyRows(l.outBuf, c.hs[T], B, l.hidden)
  result = empty([B, l.hidden])
  copyRows(result, l.outBuf, B, l.hidden)

proc bwdRnn(l: RecurrentLayer, c: RecurrentCtx, t, B: int, dh: Tensor) =
  let H = l.hidden
  let n = B * H
  let y = c.hs[t + 1].basePtr
  let dpre = l.dGiBuf.basePtr
  let g = dh.basePtr
  for i in 0..<n:
    let yy = y[i]
    dpre[i] = g[i] * (1.0'f32 - yy * yy)
  copyMem(l.dGhBuf.basePtr, dpre, n * sizeof(Scalar))

proc bwdGru(l: RecurrentLayer, c: RecurrentCtx, t, B: int, dh: Tensor) =
  let H = l.hidden
  let r = c.rSave[t].basePtr
  let z = c.zSave[t].basePtr
  let nn = c.nSave[t].basePtr
  let hPrev = c.hs[t].basePtr
  let gh = c.ghSave[t].basePtr
  let dGi = l.dGiBuf.basePtr
  let dGh = l.dGhBuf.basePtr
  let dhPrev = l.dhPrevBuf.basePtr
  zeroMem(dhPrev, B * H * sizeof(Scalar))
  zeroMem(dGi, B * 3 * H * sizeof(Scalar))
  zeroMem(dGh, B * 3 * H * sizeof(Scalar))
  for b in 0..<B:
    let o = b * 3 * H
    let ho = b * H
    for i in 0..<H:
      let zv = z[ho + i]
      let rv = r[ho + i]
      let nv = nn[ho + i]
      let hv = hPrev[ho + i]
      let dht = dh.basePtr[ho + i]
      let dn = dht * (1.0'f32 - zv)
      let dz = dht * (hv - nv)
      dhPrev[ho + i] += dht * zv
      let dnPre = dn * (1.0'f32 - nv * nv)
      let gh2 = gh[o + 2 * H + i]
      dGi[o + 2 * H + i] = dnPre
      dGh[o + 2 * H + i] = dnPre * rv
      let dr = dnPre * gh2
      let drPre = dr * rv * (1.0'f32 - rv)
      let dzPre = dz * zv * (1.0'f32 - zv)
      dGi[o + i] = drPre
      dGh[o + i] = drPre
      dGi[o + H + i] = dzPre
      dGh[o + H + i] = dzPre

proc bwdLstm(l: RecurrentLayer, c: RecurrentCtx, t, B: int, dh, dc: Tensor) =
  let H = l.hidden
  let iG = c.iSave[t].basePtr
  let fG = c.fSave[t].basePtr
  let oG = c.oSave[t].basePtr
  let gG = c.nSave[t].basePtr
  let cPrev = c.cs[t].basePtr
  let cNew = c.cs[t + 1].basePtr
  let dGi = l.dGiBuf.basePtr
  let dGh = l.dGhBuf.basePtr
  let dhPrev = l.dhPrevBuf.basePtr
  let dcPrev = l.dcPrevBuf.basePtr
  zeroMem(dhPrev, B * H * sizeof(Scalar))
  for b in 0..<B:
    let o = b * 4 * H
    let ho = b * H
    for i in 0..<H:
      let ii = iG[ho + i]
      let ff = fG[ho + i]
      let oo = oG[ho + i]
      let gg = gG[ho + i]
      let cN = cNew[ho + i]
      let tanhC = tanh(cN)
      let dht = dh.basePtr[ho + i]
      var dct = dc.basePtr[ho + i]
      let doo = dht * tanhC
      dct += dht * oo * (1.0'f32 - tanhC * tanhC)
      let dff = dct * cPrev[ho + i]
      let dii = dct * gg
      let dgg = dct * ii
      dcPrev[ho + i] = dct * ff
      let diPre = dii * ii * (1.0'f32 - ii)
      let dfPre = dff * ff * (1.0'f32 - ff)
      let doPre = doo * oo * (1.0'f32 - oo)
      let dgPre = dgg * (1.0'f32 - gg * gg)
      dGi[o + i] = diPre
      dGi[o + H + i] = dfPre
      dGi[o + 2 * H + i] = doPre
      dGi[o + 3 * H + i] = dgPre
      dGh[o + i] = diPre
      dGh[o + H + i] = dfPre
      dGh[o + 2 * H + i] = doPre
      dGh[o + 3 * H + i] = dgPre

proc accumGrads(l: RecurrentLayer, c: RecurrentCtx, t, B: int) =
  transpose2D(l.xTBuf, c.xs[t])
  matmulAccum(l.grads[0], l.xTBuf, l.dGiBuf)
  transpose2D(l.hTBuf, c.hs[t])
  matmulAccum(l.grads[1], l.hTBuf, l.dGhBuf)
  addBiasRowsGradPS(l.grads[2].basePtr, l.dGiBuf.basePtr, B,
                    l.gateCount * l.hidden)

proc scatterDx(dst: Tensor; t, B, T, inF: int; dxRow: Tensor) =
  let pd = dst.basePtr
  let ps = dxRow.basePtr
  for b in 0..<B:
    copyMem(offsetPtr(pd, (b * T + t) * inF),
            offsetPtr(ps, b * inF),
            inF * sizeof(Scalar))

proc backwardRecurrentFrom(l: RecurrentLayer, c: RecurrentCtx, gy: Tensor): Tensor =
  doAssert gy.shape.len == 2 and gy.shape[1] == l.hidden
  let B = gy.shape[0]
  doAssert B == c.lastB and c.lastT > 0
  let T = c.lastT
  ensureScratch(l, B)
  if l.dxOutBuf == nil or l.dxOutBuf.shape != @[B, T, l.inF]:
    l.dxOutBuf = zeros([B, T, l.inF])
  l.dxOutBuf.fill(0.0)
  l.dhBuf.copyInto(gy)
  l.dcBuf.fill(0.0)
  transpose2D(l.WxTBuf, l.params[0])
  transpose2D(l.WhTBuf, l.params[1])

  for t in countdown(T - 1, 0):
    case l.kind
    of rkRnn:
      bwdRnn(l, c, t, B, l.dhBuf)
      accumGrads(l, c, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      l.dhBuf.copyInto(l.dFromWhBuf)
    of rkGru:
      bwdGru(l, c, t, B, l.dhBuf)
      accumGrads(l, c, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      axpy(l.dhPrevBuf, l.dFromWhBuf, 1.0'f32)
      l.dhBuf.copyInto(l.dhPrevBuf)
    of rkLstm:
      bwdLstm(l, c, t, B, l.dhBuf, l.dcBuf)
      accumGrads(l, c, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      axpy(l.dhPrevBuf, l.dFromWhBuf, 1.0'f32)
      l.dhBuf.copyInto(l.dhPrevBuf)
      l.dcBuf.copyInto(l.dcPrevBuf)
  result = empty([B, T, l.inF])
  result.copyInto(l.dxOutBuf)

method forwardCtx*(l: RecurrentLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  ## Ctx frais : caches BPTT indépendants (poids partagés / Autograd différé).
  let c = RecurrentCtx()
  (forwardRecurrentInto(l, c, x), LayerCtx(c))

method backwardCtx*(l: RecurrentLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardRecurrentFrom(l, RecurrentCtx(ctx), gy)

method forward*(l: RecurrentLayer, x: Tensor): Tensor =
  if l.poolCtx == nil:
    l.poolCtx = RecurrentCtx()
  let y = forwardRecurrentInto(l, l.poolCtx, x)
  stashRunCtx(l, LayerCtx(l.poolCtx))
  y

method backward*(l: RecurrentLayer, gy: Tensor): Tensor =
  let c = takeRunCtx(l)
  doAssert c of RecurrentCtx
  backwardRecurrentFrom(l, RecurrentCtx(c), gy)
