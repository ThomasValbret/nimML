## Bloc SSM sélectif (projection → conv causale → scan → gating → projection).
##
## Layout entrée / sortie : [B, T, D].
## État decode : `SsmRecurrentState` externe (`ssmStep`), jamais stocké sur la Layer.
##
## Params (indices) :
##   0 inW [D,2E]  1 inB [2E]  2 convW [E,K]
##   3 ALog [E,N]  4 dtBias [E]  5 dtScale [E]  6 Dskip [E]
##   7 BW [E,N]  8 CW [E,N]
##   9 outW [E,D]  10 outB [D]
import std/math
import ../../../parallel/pool
import ../../../core/[alloc, tensor]
import ../../../ops/[gemm, simd]
import ../../layer
import ../../layers/[sequence_common, initialization]
import ./config
import ./discretize
import ./scan
import ./selective
import ./causal_conv
import ./state

type
  SsmBlockCtx* = ref object of LayerCtx
    x*: Tensor
    xBranch*: Tensor
    gate*: Tensor
    convOut*: Tensor
    act*: Tensor
    delta*: Tensor
    bSel*: Tensor
    cSel*: Tensor
    aBar*: Tensor
    bBar*: Tensor
    buX*: Tensor
    hSeq*: Tensor
    yScan*: Tensor
    gated*: Tensor
    scanKind*: SsmScanKind

  SsmBlock* = ref object of Layer
    cfg*: SsmConfig
    dInner*: int

proc siluInplace(t: Tensor) =
  let p = t.basePtr
  let n = t.numel
  # silu(x) = x * sigmoid(x)
  var tmp = newSeq[Scalar](n)
  for i in 0..<n: tmp[i] = p[i]
  sigmoidPS(p, p, n)
  for i in 0..<n: p[i] = tmp[i] * p[i]

proc siluCopy(src: Tensor): Tensor =
  result = empty(src.shape)
  result.copyInto(src)
  siluInplace(result)

proc ssmBlock*(cfg: SsmConfig; name = "ssmBlock"): SsmBlock =
  let D = cfg.d
  let E = D * cfg.expand
  let N = cfg.nState
  let K = cfg.convKernel
  result = SsmBlock(name: name, training: true, cfg: cfg, dInner: E)
  result.params = @[
    paramInit([D, 2 * E], "xavier"),           # 0 inW
    zeros([2 * E]),                            # 1 inB
    paramInit([E, K], "he"),                   # 2 convW
    zeros([E, N]),                             # 3 ALog
    zeros([E]),                                # 4 dtBias
    ones([E]),                                 # 5 dtScale
    ones([E]),                                 # 6 Dskip
    paramInit([E, N], "xavier"),               # 7 BW
    paramInit([E, N], "xavier"),               # 8 CW
    paramInit([E, D], "xavier"),               # 9 outW
    zeros([D])                                 # 10 outB
  ]
  initALog(result.params[3], cfg.dtMin, cfg.dtMax)
  result.grads = newSeq[Tensor](result.params.len)
  for i, p in result.params:
    result.grads[i] = zeros(p.shape)

proc projectIn(l: SsmBlock; x: Tensor): tuple[xBranch, gate: Tensor] =
  let D = l.cfg.d
  let E = l.dInner
  let B = x.shape[0]
  let T = x.shape[1]
  let rows = B * T
  let xc = x.contiguous
  let x2 = xc.reshape([rows, D])
  let z2 = zeros([rows, 2 * E])
  matmul(z2, x2, l.params[0])
  addBiasRows(z2, l.params[1])
  let xBranch = zeros([B, T, E])
  let gate = zeros([B, T, E])
  let pZ = z2.basePtr
  let pX = xBranch.basePtr
  let pG = gate.basePtr
  for i in 0..<rows:
    for j in 0..<E:
      pX[i * E + j] = pZ[i * (2 * E) + j]
      pG[i * E + j] = pZ[i * (2 * E) + E + j]
  (xBranch, gate)

proc selectiveParams(l: SsmBlock; act: Tensor):
    tuple[delta, bSel, cSel: Tensor] =
  let E = l.dInner
  let N = l.cfg.nState
  let B = act.shape[0]
  let T = act.shape[1]
  let rows = B * T
  let a2 = act.contiguous.reshape([rows, E])
  # delta = softplus(act * dtScale + dtBias)
  let delta = zeros([B, T, E])
  let pA = act.contiguous.basePtr
  let pS = l.params[5].basePtr
  let pBias = l.params[4].basePtr
  let pD = delta.basePtr
  for i in 0..<rows:
    for j in 0..<E:
      var v = softplusScalar(pA[i * E + j] * pS[j] + pBias[j])
      clampDelta(v, l.cfg.dtMin, l.cfg.dtMax)
      pD[i * E + j] = v
  let b2 = zeros([rows, N])
  let c2 = zeros([rows, N])
  matmul(b2, a2, l.params[7])
  matmul(c2, a2, l.params[8])
  (delta, b2.reshape([B, T, N]), c2.reshape([B, T, N]))

proc runScan(l: SsmBlock; act, delta, bSel, cSel: Tensor;
             training: bool): tuple[yScan, aBar, bBar, buX, hSeq: Tensor;
                                    kind: SsmScanKind] =
  let B = act.shape[0]
  let T = act.shape[1]
  let E = l.dInner
  let N = l.cfg.nState
  let aBar = zeros([B, T, E, N])
  let bBar = zeros([B, T, E, N])
  let buX = zeros([B, T, E, N])
  let hSeq = zeros([B, T, E, N])
  let yScan = zeros([B, T, E])
  discretizeZohDiag(l.params[3], delta, bSel, aBar, bBar, zohMamba)
  packBuX(bBar, act, buX)
  let kind = resolveScanKind(l.cfg, T, training)
  case kind
  of sskParallel:
    ssmScanParallel(yScan, aBar, buX, cSel, l.params[6], act, nil, hSeq)
  of sskSequential, sskAuto:
    ssmScanSequential(yScan, aBar, buX, cSel, l.params[6], act, nil, hSeq)
  (yScan, aBar, bBar, buX, hSeq, kind)

proc projectOut(l: SsmBlock; gated: Tensor): Tensor =
  let D = l.cfg.d
  let E = l.dInner
  let B = gated.shape[0]
  let T = gated.shape[1]
  let rows = B * T
  let g2 = gated.contiguous.reshape([rows, E])
  let y2 = zeros([rows, D])
  matmul(y2, g2, l.params[9])
  addBiasRows(y2, l.params[10])
  y2.reshape([B, T, D])

proc forwardSsmBlockCtx(l: SsmBlock; x: Tensor):
    tuple[y: Tensor, ctx: LayerCtx] =
  seqShape(x, l.cfg.d)
  let xc = x.contiguous
  let (xBranch, gate) = projectIn(l, xc)
  let convOut = zeros(xBranch.shape)
  causalConv1dForward(convOut, xBranch, l.params[2], l.dInner, l.cfg.convKernel)
  let act = siluCopy(convOut)
  let (delta, bSel, cSel) = selectiveParams(l, act)
  let (yScan, aBar, bBar, buX, hSeq, kind) =
    runScan(l, act, delta, bSel, cSel, l.training)
  let gateAct = siluCopy(gate)
  let gated = zeros(yScan.shape)
  let n = yScan.numel
  mulPS(gated.basePtr, yScan.basePtr, gateAct.basePtr, n)
  let y = projectOut(l, gated)
  var ctx: LayerCtx
  if l.training:
    ctx = LayerCtx(SsmBlockCtx(
      x: trCopy(xc), xBranch: xBranch, gate: gate, convOut: convOut,
      act: act, delta: delta, bSel: bSel, cSel: cSel,
      aBar: aBar, bBar: bBar, buX: buX, hSeq: hSeq, yScan: yScan,
      gated: gated, scanKind: kind))
  else:
    ctx = LayerCtx(SsmBlockCtx())
  (y, ctx)

proc dSilu(x, g: Scalar): Scalar {.inline.} =
  ## d/dx silu(x) * g  with s = sigmoid(x)
  let s = if x > Scalar(20): Scalar(1)
          elif x < Scalar(-20): Scalar(0)
          else: Scalar(1) / (Scalar(1) + exp(-x))
  let silu = x * s
  g * (s + silu * (Scalar(1) - s))

proc backwardSsmBlockCtx(l: SsmBlock; ctx: LayerCtx; gy: Tensor): Tensor =
  let c = SsmBlockCtx(ctx)
  trCheck(c.x != nil, "ssmBlock backward without training forward")
  trCheck(gy.shape == c.x.shape, "ssmBlock gy shape")
  let D = l.cfg.d
  let E = l.dInner
  let N = l.cfg.nState
  let B = c.x.shape[0]
  let T = c.x.shape[1]
  let rows = B * T
  let gyContig = gy.contiguous

  # outProj bwd
  let gated2 = c.gated.reshape([rows, E])
  let gy2 = gyContig.reshape([rows, D])
  let dGated = zeros([rows, E])
  matmulBA(dGated, gy2, l.params[9])
  let gatedT = gated2.transpose.contiguous
  matmulAccum(l.grads[9], gatedT, gy2)
  addBiasRowsGradPS(l.grads[10].basePtr, gy2.basePtr, rows, D)
  let dGatedT = dGated.reshape([B, T, E])

  # gated = yScan * silu(gate)
  let gateAct = siluCopy(c.gate)
  let dYScan = zeros([B, T, E])
  let dGateAct = zeros([B, T, E])
  let pDg = dGatedT.basePtr
  let pYs = c.yScan.basePtr
  let pGateAct = gateAct.basePtr
  let pDy = dYScan.basePtr
  let pDga = dGateAct.basePtr
  for i in 0..<rows * E:
    pDy[i] = pDg[i] * pGateAct[i]
    pDga[i] = pDg[i] * pYs[i]
  let dGate = zeros([B, T, E])
  let pGateRaw = c.gate.basePtr
  let pDgOut = dGate.basePtr
  for i in 0..<rows * E:
    pDgOut[i] = dSilu(pGateRaw[i], pDga[i])

  # scan bwd
  let gaBar = zeros(c.aBar.shape)
  let gBuX = zeros(c.buX.shape)
  let gCSel = zeros(c.cSel.shape)
  let gDskip = zeros([E])
  let gActFromScan = zeros([B, T, E])
  ssmScanSequentialBwd(dYScan, c.aBar, c.buX, c.cSel, l.params[6], c.act,
                       nil, c.hSeq, gaBar, gBuX, gCSel, gDskip, gActFromScan, nil)
  for i in 0..<E:
    l.grads[6].basePtr[i] += gDskip[i]

  # packBuX / discretize grads (approx chain for BuX → bBar → B, delta ; aBar → A, delta)
  # buX = bBar * act  →  gbBar = gBuX * act ; gAct += gBuX * bBar
  let gBBar = zeros(c.bBar.shape)
  let gAct = zeros([B, T, E])
  gAct.copyInto(gActFromScan)
  let pGBu = gBuX.basePtr
  let pAct = c.act.basePtr
  let pBb = c.bBar.basePtr
  let pGBb = gBBar.basePtr
  let pGAct = gAct.basePtr
  parallelForWork(rows*E,float64(rows)*float64(E)*float64(N),
    proc(lo,hi:int) {.gcsafe.} =
      for task in lo..<hi:
        let bi=task div E div T
        let t=(task div E) mod T
        let d=task mod E
        let xv = pAct[(bi * T + t) * E + d]
        let base = ((bi * T + t) * E + d) * N
        var s = Scalar(0)
        for n in 0..<N:
          pGBb[base + n] = pGBu[base + n] * xv
          s += pGBu[base + n] * pBb[base + n]
        pGAct[(bi * T + t) * E + d] += s
  )

  # Mamba ZOH: aBar = exp(delta * A) ; bBar = delta * B
  # A = -exp(ALog)
  let gDelta = zeros([B, T, E])
  let gBSel = zeros([B, T, N])
  let pALog = l.params[3].basePtr
  let pDt = c.delta.basePtr
  let pBSel = c.bSel.basePtr
  let pGradALog = l.grads[3].basePtr
  let pGradABar = gaBar.basePtr
  let pGradDelta = gDelta.basePtr
  let pGradBSel = gBSel.basePtr
  let pABar=c.aBar.basePtr
  # Alias-sensitive public parameter slots retain the original serial body.
  var separate=true
  for input in l.params & @[c.delta,c.bSel,c.aBar,gaBar,gBBar]:
    if sameBuffer(l.grads[3],input): separate=false
  if not separate or parallelCapacity()<=1 or float64(rows)*float64(E)*float64(N)<65536.0:
    for bi in 0..<B:
      for t in 0..<T:
        for d in 0..<E:
          let dt = pDt[(bi * T + t) * E + d]
          var gDt = Scalar(0)
          for n in 0..<N:
            let aLog = pALog[d * N + n]
            let a = aFromLog(aLog)
            let ab = c.aBar.basePtr[((bi * T + t) * E + d) * N + n]
            let gab = pGradABar[((bi * T + t) * E + d) * N + n]
            # daBar/dALog = ab * dt * A  (A = -exp(aLog); dA/dALog = A)
            pGradALog[d * N + n] += gab * ab * dt * a
            gDt += gab * ab * a
            let gbb = pGBb[((bi * T + t) * E + d) * N + n]
            # bBar = dt * B → gB += gbb * dt ; gDt += gbb * B
            pGradBSel[(bi * T + t) * N + n] += gbb * dt
            gDt += gbb * pBSel[(bi * T + t) * N + n]
          pGradDelta[(bi * T + t) * E + d] += gDt
  else:
    # Each row owns gDelta/gBSel. Sum over d/n exactly as before.
    parallelForWork(rows,float64(rows)*float64(E)*float64(N),
      proc(lo,hi:int) {.gcsafe.} =
        for row in lo..<hi:
          for d in 0..<E:
            let dt=pDt[row*E+d]
            var gDt=Scalar(0)
            for n in 0..<N:
              let i=(row*E+d)*N+n
              let a=aFromLog(pALog[d*N+n])
              let ab=pABar[i]; let gab=pGradABar[i]; let gbb=pGBb[i]
              gDt+=gab*ab*a
              pGradBSel[row*N+n]+=gbb*dt
              gDt+=gbb*pBSel[row*N+n]
            pGradDelta[row*E+d]+=gDt)
    # Each channel owns its ALog gradient, in original row order.
    parallelForWork(E,float64(rows)*float64(E)*float64(N),
      proc(lo,hi:int) {.gcsafe.} =
        for d in lo..<hi:
          for row in 0..<rows:
            let dt=pDt[row*E+d]
            for n in 0..<N:
              let i=(row*E+d)*N+n
              let a=aFromLog(pALog[d*N+n])
              pGradALog[d*N+n]+=pGradABar[i]*pABar[i]*dt*a)

  # C proj: cSel = act @ CW
  let act2 = c.act.reshape([rows, E])
  let gC2 = gCSel.reshape([rows, N])
  let dActFromC = zeros([rows, E])
  matmulBA(dActFromC, gC2, l.params[8])
  let aT = act2.transpose.contiguous
  matmulAccum(l.grads[8], aT, gC2)
  for i in 0..<rows * E:
    pGAct[i] += dActFromC.basePtr[i]

  # B proj
  let gB2 = gBSel.reshape([rows, N])
  let dActFromB = zeros([rows, E])
  matmulBA(dActFromB, gB2, l.params[7])
  matmulAccum(l.grads[7], aT, gB2)
  for i in 0..<rows * E:
    pGAct[i] += dActFromB.basePtr[i]

  # delta = softplus(act * scale + bias) → gRaw = gDelta * sigmoid(raw)
  let pS = l.params[5].basePtr
  let pBias = l.params[4].basePtr
  let pGS = l.grads[5].basePtr
  let pGBias = l.grads[4].basePtr
  for i in 0..<rows:
    for j in 0..<E:
      let raw = pAct[i * E + j] * pS[j] + pBias[j]
      let s = if raw > Scalar(20): Scalar(1)
              elif raw < Scalar(-20): Scalar(0)
              else: Scalar(1) / (Scalar(1) + exp(-raw))
      let gRaw = pGradDelta[i * E + j] * s
      pGAct[i * E + j] += gRaw * pS[j]
      pGS[j] += gRaw * pAct[i * E + j]
      pGBias[j] += gRaw

  # silu on convOut
  let dConv = zeros([B, T, E])
  let pCo = c.convOut.basePtr
  let pDc = dConv.basePtr
  for i in 0..<rows * E:
    pDc[i] = dSilu(pCo[i], pGAct[i])

  # causal conv bwd
  let dXBranch = zeros([B, T, E])
  causalConv1dBackward(dXBranch, l.grads[2], dConv, c.xBranch, l.params[2],
                        E, l.cfg.convKernel)

  # inProj bwd: concat(xBranch, gate)
  let dZ = zeros([rows, 2 * E])
  let pDx = dXBranch.basePtr
  let pDg2 = dGate.basePtr
  let pDz = dZ.basePtr
  for i in 0..<rows:
    for j in 0..<E:
      pDz[i * (2 * E) + j] = pDx[i * E + j]
      pDz[i * (2 * E) + E + j] = pDg2[i * E + j]
  let x2 = c.x.reshape([rows, D])
  let dx2 = zeros([rows, D])
  matmulBA(dx2, dZ, l.params[0])
  let x2T = x2.transpose.contiguous
  matmulAccum(l.grads[0], x2T, dZ)
  addBiasRowsGradPS(l.grads[1].basePtr, dZ.basePtr, rows, 2 * E)
  dx2.reshape([B, T, D])

method forwardCtx*(l: SsmBlock, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardSsmBlockCtx(l, x)

method backwardCtx*(l: SsmBlock, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardSsmBlockCtx(l, ctx, gy)

method forward*(l: SsmBlock, x: Tensor): Tensor =
  let pair = forwardSsmBlockCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: SsmBlock, gy: Tensor): Tensor =
  backwardSsmBlockCtx(l, takeRunCtx(l), gy)

proc ssmStep*(l: SsmBlock; xTok: Tensor; state: SsmRecurrentState): Tensor =
  ## Un token [B, D] → logits features [B, D] ; met à jour `state` in-place.
  trCheck(xTok.shape.len == 2 and xTok.shape[1] == l.cfg.d, "ssmStep x shape")
  trCheck(state != nil and state.h != nil, "nil SSM state")
  let B = xTok.shape[0]
  let E = l.dInner
  let N = l.cfg.nState
  let K = l.cfg.convKernel
  trCheck(state.h.shape == @[B, E, N], "state.h shape")
  # Fake T=1 path through projections
  let xSeq = xTok.contiguous.reshape([B, 1, l.cfg.d])
  let (xBranch, gate) = projectIn(l, xSeq)
  # Update causal conv ring + compute conv out for t
  let xb = xBranch.contiguous
  let yConv = zeros([B, E])
  let pW = l.params[2].basePtr
  let pXb = xb.basePtr
  let pYc = yConv.basePtr
  let pRing = state.conv.basePtr
  let ringLen = max(K - 1, 0)
  let aliasRing=sameBuffer(state.conv,l.params[2]) or sameBuffer(state.conv,xb)
  parallelForWork(B*E,(if aliasRing: 0.0 else: float64(B)*float64(E)*float64(K)),
    proc(lo,hi:int) {.gcsafe.} =
      for task in lo..<hi:
        let c=task mod E
        var acc=pW[c*K]*pXb[task]
        for k in 1..<K:
          let idx=ringLen-k
          if idx>=0: acc+=pW[c*K+k]*pRing[task*ringLen+idx]
        pYc[task]=acc
        if ringLen>0 and not aliasRing:
          let base=task*ringLen
          for i in 0..<(ringLen-1):
            pRing[base+i]=pRing[base+i+1]
          pRing[base+ringLen-1]=pXb[task])
  if aliasRing and ringLen>0:
    for task in 0..<B*E:
      let base=task*ringLen
      for i in 0..<(ringLen-1):
        pRing[base+i]=pRing[base+i+1]
      pRing[base+ringLen-1]=pXb[task]

  let actSeq = siluCopy(yConv.reshape([B, 1, E]))
  let (delta, bSel, cSel) = selectiveParams(l, actSeq)
  let aBar4 = zeros([B, 1, E, N])
  let bBar4 = zeros([B, 1, E, N])
  let buX4 = zeros([B, 1, E, N])
  discretizeZohDiag(l.params[3], delta, bSel, aBar4, bBar4, zohMamba)
  packBuX(bBar4, actSeq, buX4)
  let aBar=aBar4.reshape([B,E,N])
  let buX=buX4.reshape([B,E,N])
  let act=actSeq.reshape([B,E])
  let yOne = zeros([B, E])
  let cOne = cSel.reshape([B, N])
  ssmScanStep(yOne, state.h, aBar, buX, cOne, l.params[6], act)
  let gateAct = siluCopy(gate.reshape([B, E]))
  let gated = zeros([B, E])
  mulPS(gated.basePtr, yOne.basePtr, gateAct.basePtr, B * E)
  projectOut(l, gated.reshape([B, 1, E])).reshape([B, l.cfg.d])
