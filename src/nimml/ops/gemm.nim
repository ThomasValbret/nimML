## GEMM bloqué BLIS-like + micro-noyau 8×8 (AVX2/FMA ou scalaire).
## Améliorations P2 : buffers de pack thread-local réutilisés, prefetch,
## NC élargi, matmulAccum sans tenseur temporaire.
import ../core/[alloc, tensor]
import ../parallel/pool
import ./simd

const
  MR* = 8
  NR* = 8
  KC* = 256
  NC* = 384
  MC* = 128

{.emit: """
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
""".}

var tlAPack {.threadvar.}: pointer
var tlAPackCap {.threadvar.}: int
var tlBPack {.threadvar.}: pointer
var tlBPackCap {.threadvar.}: int

proc ensureAPack(need: int): ptr UncheckedArray[Scalar] {.inline.} =
  if need <= 0: return nil
  if tlAPackCap < need:
    if tlAPack != nil: deallocShared(tlAPack)
    tlAPack = allocShared0(need * sizeof(Scalar))
    if tlAPack == nil:
      raise newException(OutOfMemDefect, "gemm packA: allocation impossible")
    tlAPackCap = need
  cast[ptr UncheckedArray[Scalar]](tlAPack)

proc ensureBPack(need: int): ptr UncheckedArray[Scalar] {.inline.} =
  if need <= 0: return nil
  if tlBPackCap < need:
    if tlBPack != nil: deallocShared(tlBPack)
    tlBPack = allocShared0(need * sizeof(Scalar))
    if tlBPack == nil:
      raise newException(OutOfMemDefect, "gemm packB: allocation impossible")
    tlBPackCap = need
  cast[ptr UncheckedArray[Scalar]](tlBPack)

proc micro8x8*(c: ptr UncheckedArray[Scalar], ldc: int,
               ap, b: ptr UncheckedArray[Scalar],
               ldb, kc: int) {.inline.} =
  {.emit: """
  {
    const float* pa = (const float*)`ap`;
    const float* pb = (const float*)`b`;
    float* pc = (float*)`c`;
    long D = (long)`ldc`, B = (long)`ldb`, K = (long)`kc`;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 acc[8];
    for (int r = 0; r < 8; ++r) acc[r] = _mm256_loadu_ps(pc + r * D);
    for (long k = 0; k < K; ++k) {
      #if defined(__GNUC__) || defined(__clang__)
      if (k + 1 < K) {
        _mm_prefetch((const char*)(pb + (k + 1) * B), _MM_HINT_T0);
        _mm_prefetch((const char*)(pa + (k + 1) * 8), _MM_HINT_T0);
      }
      #endif
      const __m256 vb = _mm256_loadu_ps(pb + k * B);
      for (int r = 0; r < 8; ++r)
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(pa[k * 8 + r]), vb, acc[r]);
    }
    for (int r = 0; r < 8; ++r) _mm256_storeu_ps(pc + r * D, acc[r]);
    #else
    for (long k = 0; k < K; ++k)
      for (int r = 0; r < 8; ++r) {
        const float av = pa[k * 8 + r];
        float* crow = pc + r * D;
        const float* brow = pb + k * B;
        for (int j = 0; j < 8; ++j)
          crow[j] += av * brow[j];
      }
    #endif
  }
  """.}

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
    for k in 0..<kc:
      let base = (k0 + k)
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
    for k in 0..<kc:
      let row = (k0 + k) * ldb + j0 + j
      for col in 0..<NR:
        dst[d] = if col < nj: src[row + col] else: 0.0
        inc d
    j += NR

proc gemmKernel(c, a, b: Tensor, zeroC: bool) =
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or c.buf == a.buf or c.buf == b.buf:
    raise newException(ValueError, "gemm: sortie contigue sans alias requise")
  let ac = a.contiguous
  let bc = b.contiguous
  if zeroC: c.fill(0.0)
  if M == 0 or N == 0 or K == 0: return

  let pa = ac.basePtr
  let pb = bc.basePtr
  let pc = c.basePtr

  let bpSize = NC * KC + NR * KC
  let apSize = MC * KC + MR * KC
  let bp = ensureBPack(bpSize)

  var jc = 0
  while jc < N:
    let nc = min(NC, N - jc)
    var kcb = 0
    while kcb < K:
      let kcp = min(KC, K - kcb)
      packB(pb, N, kcb, kcp, jc, nc, bp)

      let nBlocks = (M + MC - 1) div MC
      parallelForChunks(nBlocks, proc(t0, t1: int) {.gcsafe.} =
        let alp = ensureAPack(apSize)
        for ib in t0..<t1:
          let ic = ib * MC
          let mc = min(MC, M - ic)
          packA(pa, K, ic, mc, kcb, kcp, alp)
          var jr = 0
          while jr < nc:
            let nR = min(NR, nc - jr)
            var ir = 0
            while ir < mc:
              let mR = min(MR, mc - ir)
              let cOff = (ic + ir) * N + (jc + jr)
              let aOff = (ir div MR) * MR * kcp
              let bOff = (jr div NR) * NR * kcp
              if mR == MR and nR == NR:
                micro8x8(offsetPtr(pc, cOff), N,
                         offsetPtr(alp, aOff), offsetPtr(bp, bOff),
                         NR, kcp)
              else:
                microTail(offsetPtr(pc, cOff), N,
                          offsetPtr(alp, aOff), offsetPtr(bp, bOff),
                          NR, kcp, mR, nR)
              ir += MR
            jr += NR
      )
      kcb += KC
    jc += NC

proc matmul*(c, a, b: Tensor) =
  ## C = A * B (réinitialise C à zéro puis accumule tous les blocs K).
  gemmKernel(c, a, b, zeroC = true)

proc matmulAccum*(c, a, b: Tensor) =
  ## C += A * B (ne zéroïse pas C).
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or c.buf == a.buf or c.buf == b.buf:
    raise newException(ValueError, "matmulAccum: sortie contigue sans alias requise")
  if M * N * K < 262144:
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
  for i in 0..<bT.shape[0]:
    for j in 0..<bT.shape[1]:
      pb[j * bT.shape[0] + i] = pbt[i * bT.shape[1] + j]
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
