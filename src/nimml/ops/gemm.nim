## GEMM bloqué BLIS-like + micro-noyau 8×8 via dispatch ISA (M9 + AVX-512).
## Packing scoped et comptabilisé, prefetch dans les micro-noyaux C,
## NC élargi, matmulAccum sans tenseur temporaire.
## MR/NR=8 restent le contrat packing (API stable pour les autres workers).
import ../core/[alloc, tensor]
import ../parallel/pool
import ./simd

const
  MR* = 8
  NR* = 8
  KC* = 256
  NC* = 384
  MC* = 128

proc micro8x8*(c: ptr UncheckedArray[Scalar], ldc: int,
               ap, b: ptr UncheckedArray[Scalar],
               ldb, kc: int) {.inline.} =
  dispatchMicro8x8(c, ldc, ap, b, ldb, kc)

proc microTail*(c: ptr UncheckedArray[Scalar], ldc: int,
                ap, b: ptr UncheckedArray[Scalar],
                ldb, kc, mR, nR: int) =
  for k in 0..<kc:
    let brow = offsetPtr(b, k * ldb)
    for i in 0..<mR:
      let av = ap[k * MR + i]
      for j in 0..<nR:
        c[i * ldc + j] += av * brow[j]

proc packA*(src: ptr UncheckedArray[Scalar], lda: int,
            i0, mc, k0, kc: int,
            dst: ptr UncheckedArray[Scalar]) =
  ## [mc, kc] → blocs MR × kc en layout k-major (8 floats contigus par k).
  var d = 0
  var i = 0
  while i < mc:
    let mi = min(MR, mc - i)
    if mi == MR:
      # Complete panels: no per-coefficient tail branch. Keep the public
      # eight-row, k-major layout and the same exact input bits.
      let first = (i0 + i) * lda + k0
      for k in 0..<kc:
        let base = first + k
        dst[d] = src[base]
        dst[d+1] = src[base+lda]
        dst[d+2] = src[base+2*lda]
        dst[d+3] = src[base+3*lda]
        dst[d+4] = src[base+4*lda]
        dst[d+5] = src[base+5*lda]
        dst[d+6] = src[base+6*lda]
        dst[d+7] = src[base+7*lda]
        d += MR
    else:
      for k in 0..<kc:
        let base = k0 + k
        for r in 0..<MR:
          dst[d] = if r < mi: src[(i0 + i + r) * lda + base] else: 0.0
          inc d
    i += MR

proc packB*(src: ptr UncheckedArray[Scalar], ldb: int,
            k0, kc, j0, nc: int,
            dst: ptr UncheckedArray[Scalar]) =
  ## [kc, nc] → blocs kc × NR en layout k-major.
  var d = 0
  var j = 0
  while j < nc:
    let nj = min(NR, nc - j)
    if nj == NR:
      for k in 0..<kc:
        let row = (k0 + k) * ldb + j0 + j
        copyMem(offsetPtr(dst,d), offsetPtr(src,row), NR*sizeof(Scalar))
        d += NR
    else:
      for k in 0..<kc:
        let row = (k0 + k) * ldb + j0 + j
        for col in 0..<NR:
          dst[d] = if col < nj: src[row + col] else: 0.0
          inc d
    j += NR

proc runPackedTile(pc: ptr UncheckedArray[Scalar]; N, ic, jc, mc, nc, kcp: int;
                   ap, bp: ptr UncheckedArray[Scalar]) =
  # AVX-512 combines two complete eight-column panels without changing
  # packB layout, K order, or worker ownership. Short K stays on 8x8.
  let wide = kcp >= 64 and activeIsa() == isaAvx512Fma
  var jr = 0
  while jr < nc:
    let paired = wide and nc-jr >= 2*NR
    let nR = min(NR, nc-jr)
    let bOff = (jr div NR)*NR*kcp
    let b0 = offsetPtr(bp,bOff)
    var ir = 0
    while ir < mc:
      let mR = min(MR, mc-ir)
      let cOff = (ic+ir)*N+jc+jr
      let aOff = (ir div MR)*MR*kcp
      let aTile = offsetPtr(ap,aOff)
      let cTile = offsetPtr(pc,cOff)
      if paired:
        let b1 = offsetPtr(bp,bOff+NR*kcp)
        if mR == MR:
          if not tryDispatchMicro8x16(cTile,N,aTile,b0,b1,kcp):
            micro8x8(cTile,N,aTile,b0,NR,kcp)
            micro8x8(offsetPtr(cTile,NR),N,aTile,b1,NR,kcp)
        else:
          microTail(cTile,N,aTile,b0,NR,kcp,mR,NR)
          microTail(offsetPtr(cTile,NR),N,aTile,b1,NR,kcp,mR,NR)
      elif mR == MR and nR == NR:
        micro8x8(cTile,N,aTile,b0,NR,kcp)
      else:
        microTail(cTile,N,aTile,b0,NR,kcp,mR,nR)
      ir += MR
    jr += (if paired: 2*NR else: NR)

proc gemmKernel(c, a, b: Tensor, zeroC: bool) =
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or sameBuffer(c, a) or sameBuffer(c, b):
    raise newException(ValueError, "gemm: sortie contigue sans alias requise")
  let ac = a.contiguous
  let bc = b.contiguous
  if zeroC: c.fill(0.0)
  if M == 0 or N == 0 or K == 0: return
  let pa = ac.basePtr
  let pb = bc.basePtr
  let pc = c.basePtr
  let capacity = parallelCapacity()
  let work = float64(M)*float64(N)*float64(K)

  # Decode: B is already row-major. Use contiguous vector AXPY slices
  # directly instead of repacking the entire weight matrix at every token.
  # Each tile accumulates the whole K dimension in the same order.
  if M <= 4 and N >= 64 and work >= 262144.0:
    # Larger chunks reduce false sharing; no synchronization per K panel.
    let target = max(1, min(capacity, N div 128))
    let width = max(128, ((N-1) div target div 16 + 1)*16)
    let tiles = (N-1) div width+1
    parallelForWork(M*tiles, work, proc(lo,hi: int) {.gcsafe.} =
      for task in lo..<hi:
        let row = task div tiles
        let first = (task mod tiles)*width
        let count = min(width, N-first)
        let dst = offsetPtr(pc,row*N+first)
        for k in 0..<K:
          axpyPS(dst, offsetPtr(pb,k*N+first), pa[row*K+k],count)
    )
    return

  let nBlocks = (M-1) div MC+1
  let kMax = min(KC,K)
  let apSize = ((min(MC,M)-1) div MR+1)*MR*kMax

  # 2D ownership for wide/medium shapes with too few row blocks. Each
  # worker owns complete (M,N) tiles and all their K panels. Packing scratch
  # is reused within the job, not retained in TLS after shutdown.
  if capacity > nBlocks and N >= 128 and work >= 524288.0:
    let wantCols = max(1, (capacity+nBlocks-1) div nBlocks)
    let colWidth = min(NC, max(64, ((N-1) div wantCols div NR+1)*NR))
    let nCols = (N-1) div colWidth+1
    if nCols > 1:
      let bpSize = ((min(colWidth,N)-1) div NR+1)*NR*kMax
      parallelForWork(nBlocks*nCols, work, proc(lo,hi: int) {.gcsafe.} =
        let ab = newScratchBuffer(apSize)
        let bb = newScratchBuffer(bpSize)
        for task in lo..<hi:
          let ic = (task div nCols)*MC
          let jc = (task mod nCols)*colWidth
          let mc = min(MC,M-ic)
          let nc = min(colWidth,N-jc)
          var k = 0
          while k < K:
            let kc = min(KC,K-k)
            packA(pa,K,ic,mc,k,kc,ab.data)
            packB(pb,N,k,kc,jc,nc,bb.data)
            runPackedTile(pc,N,ic,jc,mc,nc,kc,ab.data,bb.data)
            k += kc
      )
      return

  # Large M: shared B packing, row tiles. Keep the existing locality policy,
  # avoid pool submissions for small work and use bounded scoped buffers.
  let bpSize = ((min(NC,N)-1) div NR+1)*NR*kMax
  let bb = newScratchBuffer(bpSize)
  var jc = 0
  while jc < N:
    let nc = min(NC,N-jc)
    var kcb = 0
    while kcb < K:
      let kcp = min(KC,K-kcb)
      packB(pb,N,kcb,kcp,jc,nc,bb.data)
      parallelForWork(nBlocks,float64(M)*float64(nc)*float64(kcp),
        proc(lo,hi: int) {.gcsafe.} =
          let ab = newScratchBuffer(apSize)
          for ib in lo..<hi:
            let ic = ib*MC
            let mc = min(MC,M-ic)
            packA(pa,K,ic,mc,kcb,kcp,ab.data)
            runPackedTile(pc,N,ic,jc,mc,nc,kcp,ab.data,bb.data)
      )
      kcb += kcp
    jc += nc

proc matmul*(c, a, b: Tensor) =
  ## C = A * B (réinitialise C à zéro puis accumule tous les blocs K).
  gemmKernel(c, a, b, zeroC = true)

proc matmulAccum*(c, a, b: Tensor) =
  ## C += A * B (ne zéroïse pas C).
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or sameBuffer(c, a) or sameBuffer(c, b):
    raise newException(ValueError, "matmulAccum: sortie contigue sans alias requise")
  if float64(M)*float64(N)*float64(K) < 262144.0:
    let ac = a.contiguous; let bc = b.contiguous
    let pa = ac.basePtr; let pb = bc.basePtr; let pc = c.basePtr
    for i in 0..<M:
      for k in 0..<K:
        let aik = pa[i * K + k]
        if aik != 0.0:
          axpyPS(offsetPtr(pc, i * N), offsetPtr(pb, k * N), aik, N)
    return
  gemmKernel(c, a, b, zeroC = false)

proc matmulBA*(c, a, bT: Tensor) =
  ## C = A * B^T
  doAssert a.shape.len == 2 and bT.shape.len == 2
  doAssert a.shape[1] == bT.shape[1]
  var b = empty(@[bT.shape[1], bT.shape[0]])
  let btc = bT.contiguous
  let pb = b.basePtr; let pbt = btc.basePtr
  let rows = bT.shape[0]
  let cols = bT.shape[1]
  parallelForWork(cols,float64(rows)*float64(cols), proc(lo,hi: int) {.gcsafe.} =
    for j in lo..<hi:
      for i in 0..<rows:
        pb[j*rows+i] = pbt[i*cols+j])
  matmul(c, a, b)

proc matvec*(y, a, x: Tensor) =
  ## y = A * x
  doAssert a.shape.len == 2 and x.shape.len == 1
  doAssert a.shape[1] == x.numel and y.numel == a.shape[0]
  let M = a.shape[0]; let N = a.shape[1]
  let ac = a.contiguous; let xc = x.contiguous
  let pa = ac.basePtr; let px = xc.basePtr; let py = y.basePtr
  parallelForChunks(M, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      py[i] = dotRangePS(offsetPtr(pa, i * N), px, N))

proc addBiasRows*(y: Tensor, bias: Tensor) =
  ## y[i, :] += bias[:] pour y [rows, cols] contigu et bias [cols].
  doAssert y.shape.len == 2 and bias.shape.len == 1
  doAssert y.shape[1] == bias.shape[0]
  doAssert y.isContiguous and bias.isContiguous
  let rows = y.shape[0]
  let cols = y.shape[1]
  if rows == 0 or cols == 0: return
  addBiasRowsPS(y.basePtr, bias.basePtr, rows, cols)
