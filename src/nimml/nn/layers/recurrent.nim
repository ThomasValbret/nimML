## Couches récurrentes RNN / GRU / LSTM (portes fusionnées + BPTT économe).
##
## Contrats:
## - Entrée `x` : [B, T, inF] (contigu recommandé).
## - Sortie : dernier état caché [B, hidden].
## - Portes : GEMM entrée + GEMM récurrent couvrant toutes les portes, puis
##   activations / mises à jour fusionnées (SIMD via `ops/simd`).
## - BPTT : buffers préalloués réutilisés une fois la capacité (B, T) connue.
import std/math
import ../../core/[alloc, tensor]
import ../../ops/[gemm, simd, elementwise, linalg]
import ../layer
import ./initialization

type
  RnnKind* = enum
    rkRnn, rkGru, rkLstm

  RecurrentLayer* = ref object of Layer
    kind*: RnnKind
    inF*, hidden*: int
    gateCount: int
    lastB, lastT: int
    capT: int
    ## BPTT : indexés par pas de temps.
    xs: seq[Tensor]       ## x_t [B, inF]
    hs: seq[Tensor]       ## h_t [B, H] ; hs[0] = h_{-1}
    cs: seq[Tensor]       ## c_t LSTM ; cs[0] = c_{-1}
    ## GRU/LSTM caches
    rSave: seq[Tensor]    ## r_t
    zSave: seq[Tensor]    ## z_t
    nSave: seq[Tensor]    ## n_t / g_t (post-tanh)
    iSave, fSave, oSave: seq[Tensor]
    ## Contributions linéaires [B, G*H] pour le backward des poids.
    giSave: seq[Tensor]
    ghSave: seq[Tensor]
    ## Scratch réutilisé (pas de séquence T).
    giBuf, ghBuf: Tensor
    dGiBuf, dGhBuf: Tensor
    dhBuf, dcBuf, dhPrevBuf, dcPrevBuf: Tensor
    dxBuf: Tensor
    dFromWhBuf: Tensor
    xTBuf, hTBuf: Tensor   ## transposées pour accumGrads
    WxTBuf, WhTBuf: Tensor ## Wx^T / Wh^T pour éviter matmulBA (alloue)
    outBuf: Tensor         ## sortie forward [B, H]
    dxOutBuf: Tensor       ## sortie backward [B, T, inF]

proc gateMul(kind: RnnKind): int {.inline.} =
  case kind
  of rkRnn: 1
  of rkGru: 3
  of rkLstm: 4

proc initRecurrent(kind: RnnKind, inF, hidden: int, name: string): RecurrentLayer =
  doAssert inF > 0 and hidden > 0
  let g = gateMul(kind)
  result = RecurrentLayer(
    name: name, training: true, kind: kind, inF: inF, hidden: hidden,
    gateCount: g, lastB: 0, lastT: 0, capT: 0)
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

proc rnnLayer*(inF, hidden: int, name = "rnn"): RecurrentLayer =
  initRecurrent(rkRnn, inF, hidden, name)

proc gruLayer*(inF, hidden: int, name = "gru"): RecurrentLayer =
  initRecurrent(rkGru, inF, hidden, name)

proc lstmLayer*(inF, hidden: int, name = "lstm"): RecurrentLayer =
  initRecurrent(rkLstm, inF, hidden, name)

proc allocStep(l: RecurrentLayer, B, t: int) =
  let H = l.hidden
  let G = l.gateCount
  if l.xs[t] == nil or l.xs[t].shape[0] != B:
    l.xs[t] = zeros([B, l.inF])
  if l.hs[t] == nil or l.hs[t].shape[0] != B:
    l.hs[t] = zeros([B, H])
  if l.giSave[t] == nil or l.giSave[t].shape[0] != B:
    l.giSave[t] = zeros([B, G * H])
    l.ghSave[t] = zeros([B, G * H])
  case l.kind
  of rkRnn:
    discard
  of rkGru:
    if l.rSave[t] == nil or l.rSave[t].shape[0] != B:
      l.rSave[t] = zeros([B, H])
      l.zSave[t] = zeros([B, H])
      l.nSave[t] = zeros([B, H])
  of rkLstm:
    if l.cs[t] == nil or l.cs[t].shape[0] != B:
      l.cs[t] = zeros([B, H])
    if l.iSave[t] == nil or l.iSave[t].shape[0] != B:
      l.iSave[t] = zeros([B, H])
      l.fSave[t] = zeros([B, H])
      l.oSave[t] = zeros([B, H])
      l.nSave[t] = zeros([B, H])

proc ensureBuffers(l: RecurrentLayer, B, T: int) =
  let H = l.hidden
  let G = l.gateCount
  let needCap = max(T, l.capT)
  if l.xs.len < needCap:
    l.xs.setLen(needCap)
    l.giSave.setLen(needCap)
    l.ghSave.setLen(needCap)
    case l.kind
    of rkRnn: discard
    of rkGru:
      l.rSave.setLen(needCap)
      l.zSave.setLen(needCap)
      l.nSave.setLen(needCap)
    of rkLstm:
      l.iSave.setLen(needCap)
      l.fSave.setLen(needCap)
      l.oSave.setLen(needCap)
      l.nSave.setLen(needCap)
  if l.hs.len < needCap + 1:
    l.hs.setLen(needCap + 1)
  if l.kind == rkLstm and l.cs.len < needCap + 1:
    l.cs.setLen(needCap + 1)
  l.capT = needCap

  for t in 0..<T:
    allocStep(l, B, t)
  # h_0 / c_0 et h_T slot
  for t in 0..T:
    if l.hs[t] == nil or l.hs[t].shape[0] != B:
      l.hs[t] = zeros([B, H])
    if l.kind == rkLstm and (l.cs[t] == nil or l.cs[t].shape[0] != B):
      l.cs[t] = zeros([B, H])

  if l.giBuf == nil or l.giBuf.shape[0] != B:
    l.giBuf = zeros([B, G * H])
    l.ghBuf = zeros([B, G * H])
    l.dGiBuf = zeros([B, G * H])
    l.dGhBuf = zeros([B, G * H])
    l.dhBuf = zeros([B, H])
    l.dcBuf = zeros([B, H])
    l.dhPrevBuf = zeros([B, H])
    l.dcPrevBuf = zeros([B, H])
    l.dxBuf = zeros([B, l.inF])
    l.dFromWhBuf = zeros([B, H])
    l.xTBuf = zeros([l.inF, B])
    l.hTBuf = zeros([H, B])
    l.WxTBuf = zeros([G * H, l.inF])
    l.WhTBuf = zeros([G * H, H])
    l.outBuf = zeros([B, H])
  if l.dxOutBuf == nil or l.dxOutBuf.shape != @[B, T, l.inF]:
    l.dxOutBuf = zeros([B, T, l.inF])
  l.lastB = B

proc copyRows(dst, src: Tensor, rows, cols: int) {.inline.} =
  copyMem(dst.basePtr, src.basePtr, rows * cols * sizeof(Scalar))

proc fillTimeContig(dst, x: Tensor; t, B, D, T: int) =
  ## Copie x[:, t, :] → dst [B, D] sans allocation.
  let src = x.basePtr
  let outp = dst.basePtr
  for b in 0..<B:
    copyMem(offsetPtr(outp, b * D), offsetPtr(src, (b * T + t) * D),
            D * sizeof(Scalar))

# ---- pas de cellule fusionnés ----

proc stepRnn(l: RecurrentLayer, t, B: int) =
  let H = l.hidden
  let n = B * H
  # pre = gi + gh ; h = tanh(pre)
  addPS(l.giSave[t].basePtr, l.giSave[t].basePtr, l.ghSave[t].basePtr, n)
  tanhPS(l.hs[t + 1].basePtr, l.giSave[t].basePtr, n)

proc stepGru(l: RecurrentLayer, t, B: int) =
  let H = l.hidden
  let gi = l.giSave[t].basePtr
  let gh = l.ghSave[t].basePtr
  let r = l.rSave[t].basePtr
  let z = l.zSave[t].basePtr
  let nn = l.nSave[t].basePtr
  let hPrev = l.hs[t].basePtr
  let hOut = l.hs[t + 1].basePtr
  for b in 0..<B:
    let o = b * 3 * H
    let ho = b * H
    addPS(offsetPtr(r, ho), offsetPtr(gi, o), offsetPtr(gh, o), H)
    sigmoidPS(offsetPtr(r, ho), offsetPtr(r, ho), H)
    addPS(offsetPtr(z, ho), offsetPtr(gi, o + H), offsetPtr(gh, o + H), H)
    sigmoidPS(offsetPtr(z, ho), offsetPtr(z, ho), H)
    # n = tanh(gi2 + r * gh2)
    mulPS(offsetPtr(nn, ho), offsetPtr(r, ho), offsetPtr(gh, o + 2 * H), H)
    addPS(offsetPtr(nn, ho), offsetPtr(gi, o + 2 * H), offsetPtr(nn, ho), H)
    tanhPS(offsetPtr(nn, ho), offsetPtr(nn, ho), H)
    for i in 0..<H:
      let zv = z[ho + i]
      hOut[ho + i] = (1.0'f32 - zv) * nn[ho + i] + zv * hPrev[ho + i]

proc stepLstm(l: RecurrentLayer, t, B: int) =
  let H = l.hidden
  let gi = l.giSave[t].basePtr
  let gh = l.ghSave[t].basePtr
  let iG = l.iSave[t].basePtr
  let fG = l.fSave[t].basePtr
  let oG = l.oSave[t].basePtr
  let gG = l.nSave[t].basePtr
  let cPrev = l.cs[t].basePtr
  let cOut = l.cs[t + 1].basePtr
  let hOut = l.hs[t + 1].basePtr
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

proc forwardGates(l: RecurrentLayer, t, B: int) =
  ## Deux GEMM couvrant toutes les portes + biais sur la branche entrée.
  matmul(l.giSave[t], l.xs[t], l.params[0])
  addBiasRows(l.giSave[t], l.params[2])
  matmul(l.ghSave[t], l.hs[t], l.params[1])
  case l.kind
  of rkRnn: stepRnn(l, t, B)
  of rkGru: stepGru(l, t, B)
  of rkLstm: stepLstm(l, t, B)

proc forwardRecurrent(l: RecurrentLayer, x: Tensor): Tensor =
  doAssert x != nil and x.shape.len == 3 and x.shape[2] == l.inF
  let B = x.shape[0]
  let T = x.shape[1]
  doAssert B > 0 and T > 0
  let xc = if x.isContiguous: x else: x.contiguous
  ensureBuffers(l, B, T)
  l.lastT = T
  l.hs[0].fill(0.0)
  if l.kind == rkLstm:
    l.cs[0].fill(0.0)
  for t in 0..<T:
    fillTimeContig(l.xs[t], xc, t, B, l.inF, T)
    forwardGates(l, t, B)
  copyRows(l.outBuf, l.hs[T], B, l.hidden)
  ## Copie sortante : le buffer interne est réutilisé au prochain forward.
  result = empty([B, l.hidden])
  copyRows(result, l.outBuf, B, l.hidden)

# ---- backward pas ----

proc bwdRnn(l: RecurrentLayer, t, B: int, dh: Tensor) =
  let H = l.hidden
  let n = B * H
  let y = l.hs[t + 1].basePtr
  let dpre = l.dGiBuf.basePtr
  let g = dh.basePtr
  for i in 0..<n:
    let yy = y[i]
    dpre[i] = g[i] * (1.0'f32 - yy * yy)
  copyMem(l.dGhBuf.basePtr, dpre, n * sizeof(Scalar))

proc bwdGru(l: RecurrentLayer, t, B: int, dh: Tensor) =
  let H = l.hidden
  let r = l.rSave[t].basePtr
  let z = l.zSave[t].basePtr
  let nn = l.nSave[t].basePtr
  let hPrev = l.hs[t].basePtr
  let gh = l.ghSave[t].basePtr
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

proc bwdLstm(l: RecurrentLayer, t, B: int, dh, dc: Tensor) =
  let H = l.hidden
  let iG = l.iSave[t].basePtr
  let fG = l.fSave[t].basePtr
  let oG = l.oSave[t].basePtr
  let gG = l.nSave[t].basePtr
  let cPrev = l.cs[t].basePtr
  let cNew = l.cs[t + 1].basePtr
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

proc accumGrads(l: RecurrentLayer, t, B: int) =
  transpose2D(l.xTBuf, l.xs[t])
  matmulAccum(l.grads[0], l.xTBuf, l.dGiBuf)
  transpose2D(l.hTBuf, l.hs[t])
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

proc backwardRecurrent(l: RecurrentLayer, gy: Tensor): Tensor =
  doAssert gy.shape.len == 2 and gy.shape[1] == l.hidden
  let B = gy.shape[0]
  doAssert B == l.lastB and l.lastT > 0
  let T = l.lastT
  l.dxOutBuf.fill(0.0)
  l.dhBuf.copyInto(gy)
  l.dcBuf.fill(0.0)
  # Transposées des poids une fois par backward (évite matmulBA allouant).
  transpose2D(l.WxTBuf, l.params[0])
  transpose2D(l.WhTBuf, l.params[1])

  for t in countdown(T - 1, 0):
    case l.kind
    of rkRnn:
      bwdRnn(l, t, B, l.dhBuf)
      accumGrads(l, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      l.dhBuf.copyInto(l.dFromWhBuf)
    of rkGru:
      bwdGru(l, t, B, l.dhBuf)
      accumGrads(l, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      axpy(l.dhPrevBuf, l.dFromWhBuf, 1.0'f32)
      l.dhBuf.copyInto(l.dhPrevBuf)
    of rkLstm:
      bwdLstm(l, t, B, l.dhBuf, l.dcBuf)
      accumGrads(l, t, B)
      matmul(l.dxBuf, l.dGiBuf, l.WxTBuf)
      scatterDx(l.dxOutBuf, t, B, T, l.inF, l.dxBuf)
      matmul(l.dFromWhBuf, l.dGhBuf, l.WhTBuf)
      axpy(l.dhPrevBuf, l.dFromWhBuf, 1.0'f32)
      l.dhBuf.copyInto(l.dhPrevBuf)
      l.dcBuf.copyInto(l.dcPrevBuf)
  result = empty([B, T, l.inF])
  result.copyInto(l.dxOutBuf)

method forward*(l: RecurrentLayer, x: Tensor): Tensor =
  forwardRecurrent(l, x)

method backward*(l: RecurrentLayer, gy: Tensor): Tensor =
  backwardRecurrent(l, gy)
