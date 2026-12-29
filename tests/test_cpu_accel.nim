## Parité numérique des accélérations CPU (GEMM pack reuse, residual SIMD, bias fusionné).
import std/math
import nimml

proc approxMat(a, b: Tensor, eps = 1e-3): bool =
  if a.shape != b.shape: return false
  for i in 0..<a.numel:
    let x = a.basePtr[i]; let y = b.basePtr[i]
    if abs(x - y) > eps * max(1.0, max(abs(x), abs(y))): return false
  true

proc oracleMatmul(a, b: Tensor): Tensor =
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  result = zeros([M, N])
  for i in 0..<M:
    for j in 0..<N:
      var s = 0.0
      for k in 0..<K: s += a[i, k] * b[k, j]
      result[i, j] = s

block gemm_tile_tails:
  ## Formes non multiples de MR/NR/KC + multi-KC.
  for (M, K, N) in [(7, 13, 5), (8, 257, 17), (129, 513, 33), (16, 16, 16), (64, 64, 64)]:
    var A = empty([M, K]); A.randomUniformInPlace(-0.5, 0.5)
    var B = empty([K, N]); B.randomUniformInPlace(-0.5, 0.5)
    let C = zeros([M, N]); matmul(C, A, B)
    doAssert approxMat(C, oracleMatmul(A, B), 2e-3),
      "gemm fail M=" & $M & " K=" & $K & " N=" & $N

block matmul_accum_parity:
  var A = empty([48, 96]); A.randomUniformInPlace(-0.3, 0.3)
  var B = empty([96, 40]); B.randomUniformInPlace(-0.3, 0.3)
  let C0 = zeros([48, 40])
  matmul(C0, A, B)
  let C1 = full([48, 40], 0.25)
  matmulAccum(C1, A, B)
  let expect = empty([48, 40])
  for i in 0..<expect.numel:
    expect.basePtr[i] = C0.basePtr[i] + 0.25'f32
  doAssert approxMat(C1, expect, 2e-3)

block residual_simd_parity:
  var a = empty([1024]); a.randomUniformInPlace(-2.0, 2.0)
  var b = empty([1024]); b.randomUniformInPlace(-2.0, 2.0)
  let r = trAdd(a, b)
  for i in 0..<1024:
    doAssert abs(r.basePtr[i] - (a.basePtr[i] + b.basePtr[i])) < 1e-6

block seq_linear_bias_fusion:
  let layer = seqLinear(32, 48)
  layer.training = false
  var x = empty([2, 7, 32]); x.randomUniformInPlace(-0.5, 0.5)
  let y = forward(layer, x)
  let rows = 2 * 7
  let x2 = x.contiguous.reshape([rows, 32])
  let refY = zeros([rows, 48])
  matmul(refY, x2, layer.params[0])
  for i in 0..<rows:
    for j in 0..<48:
      refY.basePtr[i*48+j] += layer.params[1].basePtr[j]
  doAssert approxMat(y.contiguous.reshape([rows, 48]), refY, 2e-3)

block dense_bias_fusion:
  let d = dense(16, 24)
  var x = empty([5, 16]); x.randomUniformInPlace(-0.4, 0.4)
  let y = forward(d, x)
  let refY = zeros([5, 24])
  matmul(refY, x, d.W)
  addBiasRows(refY, d.b)
  doAssert approxMat(y, refY, 2e-3)

block packedPanelLayout:
  let a = empty([13,19])
  for i in 0..<a.numel: a.basePtr[i] = Scalar(i-100)
  let ap = full([2*MR*7+2], -999)
  packA(a.basePtr,19,1,11,3,7,offsetPtr(ap.basePtr,1))
  doAssert ap[0] == -999 and ap[ap.numel-1] == -999
  for tile in 0..<2:
    for k in 0..<7:
      for row in 0..<MR:
        let r = tile*MR+row
        let expected = if r < 11: a[1+r,3+k] else: 0'f32
        doAssert ap[1+tile*MR*7+k*MR+row] == expected
  let bp = full([2*NR*7+2], -999)
  packB(a.basePtr,19,2,7,3,11,offsetPtr(bp.basePtr,1))
  doAssert bp[0] == -999 and bp[bp.numel-1] == -999
  for tile in 0..<2:
    for k in 0..<7:
      for col in 0..<NR:
        let j = tile*NR+col
        let expected = if j < 11: a[2+k,3+j] else: 0'f32
        doAssert bp[1+tile*NR*7+k*NR+col] == expected

block pairedMicrokernel:
  # Exact comparison to the old two-panel FMA path, with odd output stride,
  # unaligned first coefficient, initial C values, and untouched guards.
  let ctx = newExecutionContext(threads=1,backend=backendAvx512)
  try:
    withContext(ctx):
      for k in [0,1,3,63,64,127,255,256]:
        let ap = empty([max(1,k*MR)])
        let b0 = empty([max(1,k*NR)])
        let b1 = empty([max(1,k*NR)])
        for i in 0..<ap.numel: ap[i] = Scalar((i mod 31)-15)/32'f32
        for i in 0..<b0.numel:
          b0[i] = Scalar((i mod 37)-18)/64'f32
          b1[i] = Scalar((i mod 41)-20)/64'f32
        let refC = empty([MR*35])
        let actual = empty(refC.shape)
        for i in 0..<refC.numel: refC[i] = Scalar((i mod 19)-9)/16'f32
        actual.copyInto(refC)
        let used = tryDispatchMicro8x16(offsetPtr(actual.basePtr,1),35,
                                        ap.basePtr,b0.basePtr,b1.basePtr,k)
        doAssert used == (activeIsa() == isaAvx512Fma)
        if used:
          micro8x8(offsetPtr(refC.basePtr,1),35,ap.basePtr,b0.basePtr,NR,k)
          micro8x8(offsetPtr(refC.basePtr,1+NR),35,ap.basePtr,b1.basePtr,NR,k)
        for i in 0..<refC.numel:
          doAssert cast[uint32](actual[i]) == cast[uint32](refC[i])
  finally:
    shutdown(ctx)

block pairedGemmBoundaries:
  # Full tiles, odd tails, multiple K panels, strided input, output offset,
  # one/four threads. Compare every coefficient to independent FP64 sums.
  for backend in [backendScalar,backendAuto]:
    for threads in [1,4]:
      let ctx = newExecutionContext(threads=threads,backend=backend,deterministic=true)
      try:
        withContext(ctx):
          for (m,k,n) in [(7,64,16),(8,63,16),(9,64,17),(17,65,33),
                          (64,128,64),(65,129,33),(9,321,25),(17,257,137)]:
            let a = empty([m,k])
            let bt = empty([n,k])
            for i in 0..<a.numel: a.basePtr[i] = Scalar((i*3 mod 31)-15)/32'f32
            for i in 0..<bt.numel: bt.basePtr[i] = Scalar((i*5 mod 37)-18)/64'f32
            let b = bt.transpose
            let storage = full([m+2,n], -77)
            let outp = storage.slice(0,1,m+1)
            matmul(outp,a,b)
            for i in 0..<m:
              for j in 0..<n:
                var expected = 0.0
                for z in 0..<k: expected += float64(a[i,z])*float64(b[z,j])
                doAssert abs(float64(outp[i,j])-expected) < 2e-5*max(1.0,abs(expected))
            for j in 0..<n:
              doAssert storage[0,j] == -77 and storage[m+1,j] == -77
            matmulAccum(outp,a,b)
            for i in 0..<m:
              for j in 0..<n:
                var expected = 0.0
                for z in 0..<k: expected += float64(a[i,z])*float64(b[z,j])
                doAssert abs(float64(outp[i,j])-2*expected) < 4e-5*max(1.0,abs(expected))
            for j in 0..<n:
              doAssert storage[0,j] == -77 and storage[m+1,j] == -77
      finally:
        shutdown(ctx)

proc exactMatrix(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i]),
      "matrix bit mismatch at " & $i

block transposeFallbackSource:
  # Regression for style-insensitive source/temporary name shadowing:
  # both rectangular and square shapes must read the real source.
  let ctx = newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  try:
    withContext(ctx):
      for square in [false,true]:
        let source = if square: empty([2,2]) else: empty([3,2])
        for i in 0..<source.numel: source.basePtr[i] = Scalar(i+1)
        let before = empty(source.shape)
        before.copyInto(source)
        let rhs = ones([source.shape[0],1])
        let dst = full([2,1],0.5)
        matmulAccumAT(dst,source,rhs)
        doAssert dst[0,0] == (if square: 4.5'f32 else: 9.5'f32)
        doAssert dst[1,0] == (if square: 6.5'f32 else: 12.5'f32)
        exactMatrix(source,before)
  finally:
    shutdown(ctx)

block directTransposePacking:
  for backend in [backendScalar,backendAuto]:
    for threads in [1,4]:
      let ctx = newExecutionContext(threads=threads,backend=backend,deterministic=true)
      try:
        withContext(ctx):
          for (m,k,n) in [(16,32,16),(64,64,64),(65,257,33),
                          (129,65,137),(17,513,131),(3,513,257)]:
            # Positive padded row strides and nonzero storage offsets.
            let xs = empty([k+2,m+3])
            let ws = empty([n+2,k+5])
            let aT = xs.slice(0,1,k+1).slice(1,1,m+1)
            let bT = ws.slice(0,1,n+1).slice(1,2,k+2)
            for i in 0..<k:
              for j in 0..<m: aT[i,j] = Scalar((i*7+j*3) mod 53-26)/64'f32
            for i in 0..<n:
              for j in 0..<k: bT[i,j] = Scalar((i*3+j*11) mod 47-23)/64'f32
            let a = aT.transpose
            let b = bT.transpose
            let ac = a.contiguous
            let bc = b.contiguous
            let expect = full([m,n],0.125)
            let actual = full([m,n],0.125)
            matmulAccum(expect,ac,bc)
            matmulAccumAT(actual,aT,b)
            exactMatrix(actual,expect)
            matmul(expect,ac,bc)
            matmulBA(actual,a,bT)
            exactMatrix(actual,expect)
            matmul(actual,a,b)
            exactMatrix(actual,expect)
          # Full transposed packed path must not allocate a materialized
          # operand. Scoped scratch is excluded from bufferAllocCount.
          let aT = full([64,64],0.125)
          let bT = full([64,64],0.25)
          let outp = zeros([64,64])
          resetBufferAllocCount()
          matmulAccumAT(outp,aT,bT)
          doAssert bufferAllocCount() == 0
          resetBufferAllocCount()
          matmulBA(outp,aT,bT)
          doAssert bufferAllocCount() == 0
          doAssert outp[0,0] == 2'f32
          # A frozen/aliased source must never be overwritten by a pack.
          let expected = zeros([64,64])
          matmulBA(expected,aT,bT)
          matmulBA(bT,aT,bT) # existing public snapshot semantics
          exactMatrix(expected,bT)
          let z = full([8,3],0.5)
          matmulAccumAT(z,zeros([0,8]),zeros([0,3]))
          for i in 0..<z.numel: doAssert z.basePtr[i] == 0.5'f32
      finally:
        shutdown(ctx)

block denseNoncontiguousGradient:
  let l1 = dense(64,64)
  let l2 = dense(64,64)
  l2.W.copyInto(l1.W)
  l2.b.copyInto(l1.b)
  let x = empty([64,64])
  let raw = empty([64,64])
  for i in 0..<x.numel:
    x.basePtr[i] = Scalar(i mod 43-21)/64'f32
    raw.basePtr[i] = Scalar(i mod 37-18)/64'f32
  let gy = raw.transpose
  let f1 = forwardCtx(l1,x)
  let f2 = forwardCtx(l2,x)
  let dx1 = backwardCtx(l1,f1.ctx,gy)
  let dx2 = backwardCtx(l2,f2.ctx,gy.contiguous)
  exactMatrix(dx1,dx2)
  exactMatrix(l1.grads[0],l2.grads[0])
  exactMatrix(l1.grads[1],l2.grads[1])
  setParameterTrainable(l1.pW,false)
  let f3 = forwardCtx(l1,x)
  discard backwardCtx(l1,f3.ctx,gy)
  for i in 0..<l1.grads[0].numel: doAssert l1.grads[0].basePtr[i] == 0

echo "test_cpu_accel ok"
