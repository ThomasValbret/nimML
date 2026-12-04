## GEMM bloqué BLIS-like + micro-noyau 8x8 (intrinsics AVX2/FMA ou scalaire).
## Correctifs : stride A = K, accumulation tous blocs KC, pas d'asm fragile.
import ../core/[alloc, tensor]
import ../parallel/pool
import ./simd

const
  MR* = 8
  NR* = 8
  KC* = 256
  NC* = 256
  MC* = 128

{.emit: """
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
""".}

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
    for (int r = 0; r < 8; ++r) acc[r] = _mm256_loadu_ps(pc+r*D);
    for (long k = 0; k < K; ++k) {
      __m256 vb = _mm256_loadu_ps(pb+k*B);
      for (int r = 0; r < 8; ++r)
        acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(pa[k*8+r]), vb, acc[r]);
    }
    for (int r = 0; r < 8; ++r) _mm256_storeu_ps(pc+r*D, acc[r]);
    #else
    for (long k = 0; k < K; ++k)
      for (int r = 0; r < 8; ++r)
        for (int j = 0; j < 8; ++j)
          pc[r*D+j] += pa[k*8+r]*pb[k*B+j];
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

proc matmul*(c, a, b: Tensor) =
  ## C = A * B (réinitialise C à zéro puis accumule tous les blocs K).
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]

  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or c.buf == a.buf or c.buf == b.buf:
    raise newException(ValueError, "matmul: sortie contigue sans alias requise")
  let ac = a.contiguous
  let bc = b.contiguous
  c.fill(0.0)
  if M == 0 or N == 0 or K == 0: return

  let pa = ac.basePtr
  let pb = bc.basePtr
  let pc = c.basePtr

  let bpSize = NC * KC + NR * KC
  let apSize = MC * KC + MR * KC
  let bShared = newBuffer(bpSize, DefaultAlign)
  let bp = bShared.data

  var jc = 0
  while jc < N:
    let nc = min(NC, N - jc)
    var kcb = 0
    while kcb < K:
      let kcp = min(KC, K - kcb)
      packB(pb, N, kcb, kcp, jc, nc, bp)

      let nBlocks = (M + MC - 1) div MC
      parallelForChunks(nBlocks, proc(t0, t1: int) {.gcsafe.} =
        let aLocal = allocShared0(apSize * sizeof(Scalar))
        let alp = cast[ptr UncheckedArray[Scalar]](aLocal)
        try:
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
        finally:
          deallocShared(aLocal)
      )
      kcb += KC
    jc += NC

proc matmulAccum*(c, a, b: Tensor) =
  ## C += A * B (ne zéroïse pas C).
  doAssert a.shape.len == 2 and b.shape.len == 2 and c.shape.len == 2
  doAssert a.shape[1] == b.shape[0]
  doAssert c.shape == @[a.shape[0], b.shape[1]]
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  if not c.isContiguous or c.buf == a.buf or c.buf == b.buf:
    raise newException(ValueError, "matmulAccum: sortie contigue sans alias requise")
  let ac = a.contiguous; let bc = b.contiguous
  let pa = ac.basePtr; let pb = bc.basePtr; let pc = c.basePtr
  if M * N * K < 262144:
    for i in 0..<M:
      for k in 0..<K:
        let aik = pa[i * K + k]
        if aik != 0.0:
          axpyPS(offsetPtr(pc, i * N), offsetPtr(pb, k * N), aik, N)
    return
  var tmp = zeros([M, N])
  matmul(tmp, a, b)
  let pt = tmp.basePtr
  let nn = M * N
  parallelFor(nn, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1: pc[i] += pt[i])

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
