## Audit M9 — dispatch ISA runtime, parité scalaire ↔ AVX2, sans -mavx2 global.
import std/math
import nimml

proc approx(a, b: openArray[Scalar], eps = 1e-5): bool =
  if a.len != b.len: return false
  for i in 0..<a.len:
    if abs(a[i] - b[i]) > eps * max(1.0, max(abs(a[i]), abs(b[i]))):
      return false
  true

block detect_and_name:
  let isa = activeIsa()
  echo "activeIsa=", cpuIsaName(isa), " hardwareAvx2Fma=", hardwareAvx2Fma()
  when defined(nimmlExpectAvx2):
    doAssert hardwareAvx2Fma(), "testSimd requires AVX2+FMA hardware"
    doAssert isa == isaAvx2Fma
  when defined(amd64) or defined(i386):
    if hardwareAvx2Fma():
      doAssert isa == isaAvx2Fma or defined(nimmlForceScalar)
    else:
      doAssert isa == isaScalar
  else:
    doAssert isa == isaScalar

block scalar_avx2_parity:
  const n = 64
  var a = newSeq[Scalar](n)
  var b = newSeq[Scalar](n)
  for i in 0..<n:
    a[i] = Scalar(sin(float64(i + 1) * 0.21))
    b[i] = Scalar(cos(float64(i + 1) * 0.17))
  var dS = newSeq[Scalar](n)
  var dA = newSeq[Scalar](n)
  forceIsaForTests(isaScalar)
  addPS(cast[ptr UncheckedArray[Scalar]](addr dS[0]),
        cast[ptr UncheckedArray[Scalar]](addr a[0]),
        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  let sumS = sumRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]), n)
  let dotS = dotRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]),
                        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  if hardwareAvx2Fma():
    forceIsaForTests(isaAvx2Fma)
    doAssert activeIsa() == isaAvx2Fma
    addPS(cast[ptr UncheckedArray[Scalar]](addr dA[0]),
          cast[ptr UncheckedArray[Scalar]](addr a[0]),
          cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
    doAssert approx(dS, dA, 1e-6)
    let sumA = sumRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]), n)
    let dotA = dotRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]),
                          cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
    doAssert abs(sumS - sumA) < 1e-5
    doAssert abs(dotS - dotA) < 1e-5
    # Restaure la détection matérielle.
    forceIsaForTests(detectCpuIsa())
  else:
    echo "skip AVX2 parity (no hardware)"
  echo "✔ scalar/AVX2 kernel parity (or scalar-only)"

block gemm_dispatch_parity:
  ## GEMM via micro8x8 dispatché vs oracle scalaire.
  forceIsaForTests(isaScalar)
  var A = empty([16, 16]); A.randomUniformInPlace(-0.5, 0.5)
  var B = empty([16, 16]); B.randomUniformInPlace(-0.5, 0.5)
  let C0 = zeros([16, 16]); matmul(C0, A, B)
  if hardwareAvx2Fma():
    forceIsaForTests(isaAvx2Fma)
    let C1 = zeros([16, 16]); matmul(C1, A, B)
    for i in 0..<C0.numel:
      doAssert abs(C0.basePtr[i] - C1.basePtr[i]) < 2e-4 *
        max(1.0, max(abs(C0.basePtr[i]), abs(C1.basePtr[i])))
    forceIsaForTests(detectCpuIsa())
  echo "✔ GEMM scalar vs AVX2 dispatch parity"

block portable_binary_note:
  ## Ce binaire n'est PAS compilé avec -mavx2/-mfma globaux.
  when defined(avx2):
    echo "note: -d:avx2 set (bench profile); ISA still runtime-dispatched"
  else:
    echo "✔ portable compile profile (no whole-binary -mavx2)"

echo "ISA dispatch (M9) qualification: all tests passed"
