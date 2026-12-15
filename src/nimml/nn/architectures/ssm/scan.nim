## Scan SSM diagonal : récurrence séquentielle (référence) + backward.
##
##   h_t = ABar_t ⊙ h_{t-1} + BuX_t
##   y_t = ⟨C_t, h_t⟩ + D ⊙ x_t
##
## Layouts (contigus) :
##   aBar, buX, hSeq : [B, T, D, N]   (hSeq stocke h_1..h_T)
##   c               : [B, T, N]
##   dSkip           : [D]   (peut être nil → pas de skip)
##   x               : [B, T, D]  (pour D⊙x ; nil si pas de skip)
##   y               : [B, T, D]
##   h0              : [B, D, N]  (nil = zéros)
##
## Pas d'allocation dans la boucle temps : buffers préalloués par l'appelant.
import ../../../core/[alloc, tensor]
import ../../../parallel/pool

proc ssmScanSequential*(
    y: Tensor;
    aBar, buX, c: Tensor;
    dSkip, x: Tensor;
    h0: Tensor;
    hSeq: Tensor) =
  ## Forward scan séquentiel. Écrit `y` et `hSeq` (états h_1..h_T).
  doAssert aBar.shape.len == 4
  let B = aBar.shape[0]
  let T = aBar.shape[1]
  let D = aBar.shape[2]
  let N = aBar.shape[3]
  doAssert buX.shape == aBar.shape and hSeq.shape == aBar.shape
  doAssert c.shape == @[B, T, N]
  doAssert y.shape == @[B, T, D]
  let useSkip = dSkip != nil
  if useSkip:
    doAssert dSkip.shape == @[D] and x != nil and x.shape == @[B, T, D]
    doAssert dSkip.isContiguous and x.isContiguous
  if h0 != nil:
    doAssert h0.shape == @[B, D, N] and h0.isContiguous
  doAssert aBar.isContiguous and buX.isContiguous and c.isContiguous
  doAssert y.isContiguous and hSeq.isContiguous

  let pA = aBar.basePtr
  let pBu = buX.basePtr
  let pC = c.basePtr
  let pY = y.basePtr
  let pH = hSeq.basePtr
  let pD = if useSkip: dSkip.basePtr else: nil
  let pX = if useSkip: x.basePtr else: nil

  let pH0 = if h0 != nil: h0.basePtr else: nil
  var independent = not sameBuffer(y, hSeq)
  for input in [aBar, buX, c, dSkip, x, h0]:
    if sameBuffer(y, input) or sameBuffer(hSeq, input): independent = false
  let work = if independent: float64(B)*float64(T)*float64(D)*float64(N) else: 0.0
  # Serial recurrence in time, parallel across independent (batch, channel).
  parallelForWork(B*D, work, proc(t0, t1: int) {.gcsafe.} =
    let hScratch = newScratchBuffer(N)
    let hPrev = hScratch.data
    for task in t0..<t1:
      let bi = task div D
      let d = task mod D
      # load h0
      if pH0 != nil:
        let off0 = (bi * D + d) * N
        for n in 0..<N: hPrev[n] = pH0[off0 + n]
      else:
        for n in 0..<N: hPrev[n] = Scalar(0)

      for t in 0..<T:
        let base = ((bi * T + t) * D + d) * N
        let cBase = (bi * T + t) * N
        var acc = Scalar(0)
        for n in 0..<N:
          let hv = pA[base + n] * hPrev[n] + pBu[base + n]
          pH[base + n] = hv
          hPrev[n] = hv
          acc += pC[cBase + n] * hv
        if useSkip:
          acc += pD[d] * pX[(bi * T + t) * D + d]
        pY[(bi * T + t) * D + d] = acc
  )

proc ssmScanSequentialFinalState*(hOut, hSeq: Tensor) =
  ## Copie h_T depuis hSeq [B,T,D,N] vers hOut [B,D,N].
  doAssert hSeq.shape.len == 4 and hOut.shape.len == 3
  let B = hSeq.shape[0]
  let T = hSeq.shape[1]
  let D = hSeq.shape[2]
  let N = hSeq.shape[3]
  doAssert hOut.shape == @[B, D, N]
  doAssert T >= 1
  doAssert hSeq.isContiguous and hOut.isContiguous
  let pS = hSeq.basePtr
  let pO = hOut.basePtr
  let t = T - 1
  for bi in 0..<B:
    for d in 0..<D:
      let src = ((bi * T + t) * D + d) * N
      let dst = (bi * D + d) * N
      for n in 0..<N:
        pO[dst + n] = pS[src + n]

proc ssmScanSequentialBwd*(
    gy: Tensor;
    aBar, buX, c: Tensor;
    dSkip, x: Tensor;
    h0: Tensor;
    hSeq: Tensor;
    gaBar, gBuX, gC: Tensor;
    gDSkip, gX: Tensor;
    gH0: Tensor) =
  ## Backward du scan séquentiel. Accumulе dans gaBar/gBuX/gC/(gDSkip/gX)/gH0.
  ## Nécessite hSeq du forward. ga*/g* préalloués (typ. zéros ou accum).
  doAssert aBar.shape.len == 4
  let B = aBar.shape[0]
  let T = aBar.shape[1]
  let D = aBar.shape[2]
  let N = aBar.shape[3]
  doAssert gy.shape == @[B, T, D]
  doAssert buX.shape == aBar.shape and hSeq.shape == aBar.shape
  doAssert c.shape == @[B, T, N]
  doAssert gaBar.shape == aBar.shape and gBuX.shape == aBar.shape
  doAssert gC.shape == c.shape
  let useSkip = dSkip != nil
  if useSkip:
    doAssert dSkip.shape == @[D] and x != nil and x.shape == @[B, T, D]
    doAssert gDSkip != nil and gX != nil
    doAssert gDSkip.shape == @[D] and gX.shape == @[B, T, D]
  if h0 != nil:
    doAssert gH0 != nil and gH0.shape == @[B, D, N]

  let gyContig = gy.contiguous
  let pGy = gyContig.basePtr
  let pA = aBar.basePtr
  let pH = hSeq.basePtr
  let pC = c.basePtr
  let pGA = gaBar.basePtr
  let pGBu = gBuX.basePtr
  let pGC = gC.basePtr
  let pD = if useSkip: dSkip.basePtr else: nil
  let pX = if useSkip: x.basePtr else: nil
  let pGD = if useSkip: gDSkip.basePtr else: nil
  let pGX = if useSkip: gX.basePtr else: nil
  let pH0 = if h0 != nil: h0.basePtr else: nil
  let pGH0 = if gH0 != nil: gH0.basePtr else: nil

  # Shared reductions (gC across channels and gD across batch/time)
  # are performed in separate ownership-preserving passes. Alias cases
  # keep the original serial interleaving and arithmetic order.
  let outputs = [gaBar,gBuX,gC,gDSkip,gX,gH0]
  let inputs = [gyContig,aBar,buX,c,dSkip,x,h0,hSeq]
  var independent = true
  for i, outTensor in outputs:
    if outTensor == nil: continue
    if not outTensor.isContiguous: independent = false
    for input in inputs:
      if sameBuffer(outTensor,input): independent = false
    for j in 0..<i:
      if sameBuffer(outTensor,outputs[j]): independent = false
  let work = float64(B)*float64(T)*float64(D)*float64(N)
  let separateReductions = independent and B*D > 1 and work >= 65536.0
  parallelForWork(B*D, (if separateReductions: work else: 0.0),
    proc(t0,t1: int) {.gcsafe.} =
      let ghScratch = newScratchBuffer(N)
      let hScratch = newScratchBuffer(N)
      let gh = ghScratch.data
      let hPrev = hScratch.data
      for task in t0..<t1:
        let bi = task div D
        let d = task mod D
        for n in 0..<N: gh[n] = Scalar(0)

        for t in countdown(T - 1, 0):
          let base = ((bi * T + t) * D + d) * N
          let cBase = (bi * T + t) * N
          let gyd = pGy[(bi * T + t) * D + d]

          # y = ⟨C, h⟩ + D x  →  gC += gy * h ; gh += gy * C ; gD/gX
          for n in 0..<N:
            let ht = pH[base + n]
            if not separateReductions: pGC[cBase + n] += gyd * ht
            gh[n] += gyd * pC[cBase + n]

          if useSkip:
            let xv = pX[(bi * T + t) * D + d]
            if not separateReductions: pGD[d] += gyd * xv
            pGX[(bi * T + t) * D + d] += gyd * pD[d]

          # h_t = ABar ⊙ h_{t-1} + BuX
          # resolve h_{t-1}
          if t > 0:
            let prevBase = ((bi * T + (t - 1)) * D + d) * N
            for n in 0..<N: hPrev[n] = pH[prevBase + n]
          elif pH0 != nil:
            let off0 = (bi * D + d) * N
            for n in 0..<N: hPrev[n] = pH0[off0 + n]
          else:
            for n in 0..<N: hPrev[n] = Scalar(0)

          for n in 0..<N:
            let ght = gh[n]
            pGA[base + n] += ght * hPrev[n]
            pGBu[base + n] += ght
            # gh for previous step: ABar * gh
            gh[n] = ght * pA[base + n]

        if pGH0 != nil:
          let off0 = (bi * D + d) * N
          for n in 0..<N:
            pGH0[off0 + n] += gh[n]
  )
  if separateReductions:
    # Each (batch,time) owns its entire gC row; sum channels in original order.
    parallelForWork(B*T, work, proc(t0,t1: int) {.gcsafe.} =
      for task in t0..<t1:
        let bi = task div T
        let t = task mod T
        let cBase = task * N
        for d in 0..<D:
          let base = ((bi*T+t)*D+d)*N
          let gyd = pGy[(bi*T+t)*D+d]
          for n in 0..<N:
            pGC[cBase+n] += gyd*pH[base+n]
    )
    if useSkip:
      # Each channel owns its gD scalar; batch then descending time as before.
      parallelForWork(D, float64(B)*float64(T)*float64(D),
        proc(t0,t1: int) {.gcsafe.} =
          for d in t0..<t1:
            for bi in 0..<B:
              for t in countdown(T-1,0):
                let off = (bi*T+t)*D+d
                pGD[d] += pGy[off]*pX[off]
      )

proc scanTimeBlocks(y,aBar,buX,c,dSkip,x,h0,hSeq: Tensor) =
  ## Work-efficient associative scan: parallel summaries, ordered prefix of
  ## block transforms, parallel replay from each incoming state.
  ## Block size is fixed independently of the thread budget.
  let B=aBar.shape[0]; let T=aBar.shape[1]; let D=aBar.shape[2]; let N=aBar.shape[3]
  const blockLen = 128
  let blocks = (T-1) div blockLen+1
  let channels = B*D
  let tasks = channels*blocks
  let summaryA = newScratchBuffer(tasks*N)
  let summaryB = newScratchBuffer(tasks*N)
  let pSA = summaryA.data; let pSB = summaryB.data
  let pA=aBar.basePtr; let pBu=buX.basePtr; let pC=c.basePtr
  let pY=y.basePtr; let pH=hSeq.basePtr
  let pH0=if h0!=nil: h0.basePtr else: nil
  let useSkip=dSkip!=nil
  let pD=if useSkip: dSkip.basePtr else: nil
  let pX=if useSkip: x.basePtr else: nil
  let work=float64(B)*float64(T)*float64(D)*float64(N)
  parallelForWork(tasks,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let channel=task div blocks
      let bi=channel div D; let d=channel mod D
      let first=(task mod blocks)*blockLen
      let stop=min(T,first+blockLen)
      let off=task*N
      for n in 0..<N:
        pSA[off+n]=1
        pSB[off+n]=0
      for t in first..<stop:
        let base=((bi*T+t)*D+d)*N
        for n in 0..<N:
          pSB[off+n]=pA[base+n]*pSB[off+n]+pBu[base+n]
          pSA[off+n]=pA[base+n]*pSA[off+n]
  )
  # Each channel/state component has an independent, short block prefix.
  parallelForWork(channels*N,float64(tasks)*float64(N),proc(lo,hi:int) {.gcsafe.} =
    for item in lo..<hi:
      let channel=item div N; let n=item mod N
      var hv=if pH0!=nil: pH0[item] else: Scalar(0)
      for blk in 0..<blocks:
        let i=(channel*blocks+blk)*N+n
        let incoming=hv
        hv=pSA[i]*hv+pSB[i]
        pSB[i]=incoming
  )
  parallelForWork(tasks,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let channel=task div blocks
      let bi=channel div D; let d=channel mod D
      let first=(task mod blocks)*blockLen
      let stop=min(T,first+blockLen)
      let off=task*N
      for t in first..<stop:
        let base=((bi*T+t)*D+d)*N
        var acc=Scalar(0)
        for n in 0..<N:
          let hv=pA[base+n]*pSB[off+n]+pBu[base+n]
          pSB[off+n]=hv
          pH[base+n]=hv
          acc+=pC[(bi*T+t)*N+n]*hv
        if useSkip: acc+=pD[d]*pX[(bi*T+t)*D+d]
        pY[(bi*T+t)*D+d]=acc
  )

proc ssmScanParallel*(
    y: Tensor;
    aBar, buX, c: Tensor;
    dSkip, x: Tensor;
    h0: Tensor;
    hSeq: Tensor) =
  ## Forward via prefix-scan associatif (Hillis–Steele) par canal (b,d).
  ## Opérateur : (a1,b1) ⊕ (a2,b2) = (a2⊙a1, a2⊙b1 + b2).
  ## Produit les mêmes `y` / `hSeq` que `ssmScanSequential` (parité F32).
  ## Le backward réutilise `ssmScanSequentialBwd` sur `hSeq`.
  doAssert aBar.shape.len == 4
  let B = aBar.shape[0]
  let T = aBar.shape[1]
  let D = aBar.shape[2]
  let N = aBar.shape[3]
  doAssert buX.shape == aBar.shape and hSeq.shape == aBar.shape
  doAssert c.shape == @[B, T, N]
  doAssert y.shape == @[B, T, D]
  let useSkip = dSkip != nil
  if useSkip:
    doAssert dSkip.shape == @[D] and x != nil and x.shape == @[B, T, D]
    doAssert dSkip.isContiguous and x.isContiguous
  if h0 != nil:
    doAssert h0.shape == @[B, D, N] and h0.isContiguous
  doAssert aBar.isContiguous and buX.isContiguous and c.isContiguous
  doAssert y.isContiguous and hSeq.isContiguous

  let pA = aBar.basePtr
  let pBu = buX.basePtr
  let pC = c.basePtr
  let pY = y.basePtr
  let pH = hSeq.basePtr
  let pD = if useSkip: dSkip.basePtr else: nil
  let pX = if useSkip: x.basePtr else: nil
  let pH0 = if h0 != nil: h0.basePtr else: nil

  if T == 0 or N == 0:
    ssmScanSequential(y, aBar, buX, c, dSkip, x, h0, hSeq)
    return
  var independent = not sameBuffer(y, hSeq)
  for input in [aBar, buX, c, dSkip, x, h0]:
    if sameBuffer(y, input) or sameBuffer(hSeq, input): independent = false
  # Long, thin recurrences expose time-block parallelism and avoid the
  # O(T log T) Hillis–Steele work / large per-channel scratch.
  if independent and T >= 256 and (B*D <= 8 or float64(T)*float64(N) > 65536.0):
    scanTimeBlocks(y,aBar,buX,c,dSkip,x,h0,hSeq)
    return
  # Bound private scratch to 1 MiB per active chunk; preserve alias fallback.
  let work = if independent and T*N <= 65536:
    float64(B)*float64(T)*float64(D)*float64(N)
  else: 0.0
  parallelForWork(B*D, work, proc(t0, t1: int) {.gcsafe.} =
    let bufA0 = newScratchBuffer(T*N)
    let bufB0 = newScratchBuffer(T*N)
    let bufA1 = newScratchBuffer(T*N)
    let bufB1 = newScratchBuffer(T*N)
    let hScratch = newScratchBuffer(N)
    let h0v = hScratch.data
    for task in t0..<t1:
      let bi = task div D
      let d = task mod D
      if pH0 != nil:
        let off0 = (bi * D + d) * N
        for n in 0..<N: h0v[n] = pH0[off0 + n]
      else:
        for n in 0..<N: h0v[n] = Scalar(0)

      # Charge les paires (ABar, BuX) du canal
      for t in 0..<T:
        let base = ((bi * T + t) * D + d) * N
        let toff = t * N
        for n in 0..<N:
          bufA0.data[toff + n] = pA[base + n]
          bufB0.data[toff + n] = pBu[base + n]

      var srcA = bufA0.data
      var srcB = bufB0.data
      var dstA = bufA1.data
      var dstB = bufB1.data
      var offset = 1
      while offset < T:
        for t in 0..<T:
          let toff = t * N
          if t >= offset:
            let loff = (t - offset) * N
            for n in 0..<N:
              let a2 = srcA[toff + n]
              let a1 = srcA[loff + n]
              let b1 = srcB[loff + n]
              let b2 = srcB[toff + n]
              dstA[toff + n] = a2 * a1
              dstB[toff + n] = a2 * b1 + b2
          else:
            for n in 0..<N:
              dstA[toff + n] = srcA[toff + n]
              dstB[toff + n] = srcB[toff + n]
        swap srcA, dstA
        swap srcB, dstB
        offset = offset shl 1

      # h_t = A*_t ⊙ h0 + B*_t ; y_t = ⟨C,h⟩ + D x
      for t in 0..<T:
        let base = ((bi * T + t) * D + d) * N
        let toff = t * N
        let cBase = (bi * T + t) * N
        var acc = Scalar(0)
        for n in 0..<N:
          let hv = srcA[toff + n] * h0v[n] + srcB[toff + n]
          pH[base + n] = hv
          acc += pC[cBase + n] * hv
        if useSkip:
          acc += pD[d] * pX[(bi * T + t) * D + d]
        pY[(bi * T + t) * D + d] = acc
  )

proc ssmScanStep*(
    y: Tensor;
    h: Tensor;
    aBar, buX, c: Tensor;
    dSkip, x: Tensor) =
  ## Un pas récurrent in-place sur `h` [B,D,N].
  ## aBar, buX : [B, D, N]  (un pas)
  ## c : [B, N] ; y, x : [B, D] ; dSkip : [D] ou nil
  doAssert h.shape.len == 3
  let B = h.shape[0]
  let D = h.shape[1]
  let N = h.shape[2]
  doAssert aBar.shape == @[B, D, N] and buX.shape == @[B, D, N]
  doAssert c.shape == @[B, N] and y.shape == @[B, D]
  let useSkip = dSkip != nil
  if useSkip:
    doAssert dSkip.shape == @[D] and x != nil and x.shape == @[B, D]
  doAssert h.isContiguous and aBar.isContiguous and buX.isContiguous
  doAssert c.isContiguous and y.isContiguous

  let pH = h.basePtr
  let pA = aBar.basePtr
  let pBu = buX.basePtr
  let pC = c.basePtr
  let pY = y.basePtr
  let pD = if useSkip: dSkip.basePtr else: nil
  let pX = if useSkip: x.basePtr else: nil

  var independent=not sameBuffer(y,h)
  for input in [aBar,buX,c,dSkip,x]:
    if sameBuffer(y,input) or sameBuffer(h,input): independent=false
  let work=if independent: float64(B)*float64(D)*float64(N) else: 0.0
  parallelForWork(B*D,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let bi=task div D; let d=task mod D
      let base = (bi * D + d) * N
      var acc = Scalar(0)
      for n in 0..<N:
        let hv = pA[base + n] * pH[base + n] + pBu[base + n]
        pH[base + n] = hv
        acc += pC[bi * N + n] * hv
      if useSkip:
        acc += pD[d] * pX[bi * D + d]
      pY[bi * D + d] = acc
  )
