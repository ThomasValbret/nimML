## Dispatch ISA runtime — parité scalaire ↔ AVX2 ↔ AVX-512, sans -mavx2/-mavx512 global.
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
  echo "activeIsa=", cpuIsaName(isa),
       " hardwareAvx2Fma=", hardwareAvx2Fma(),
       " hardwareAvx512Fma=", hardwareAvx512Fma(),
       " neon=", hardwareNeon(),
       " sve=", hardwareSve(),
       " dotprod=", hardwareDotProd(),
       " vnni=", hardwareAvx512Vnni(),
       " bf16=", hardwareAvx512Bf16()
  let cache = detectCpuCacheInfo()
  echo "cache L1d=", cache.l1Data, " L2=", cache.l2, " L3=", cache.l3
  when defined(nimmlExpectAvx2):
    doAssert hardwareAvx2Fma(), "testSimd requires AVX2+FMA hardware"
    doAssert isa in {isaAvx2Fma, isaAvx512Fma}
  when defined(amd64) or defined(i386):
    if hardwareAvx512Fma():
      doAssert isa == isaAvx512Fma or defined(nimmlForceScalar) or defined(nimmlForceAvx2)
    elif hardwareAvx2Fma():
      doAssert isa == isaAvx2Fma or defined(nimmlForceScalar)
    else:
      doAssert isa == isaScalar
  elif defined(arm64) or defined(aarch64):
    if hardwareNeon():
      doAssert isa == isaNeon or defined(nimmlForceScalar)
    else:
      doAssert isa == isaScalar
  else:
    doAssert isa == isaScalar

proc parityKernels(label: string, isa: CpuIsa) =
  const n = 64
  var a = newSeq[Scalar](n)
  var b = newSeq[Scalar](n)
  for i in 0..<n:
    a[i] = Scalar(sin(float64(i + 1) * 0.21))
    b[i] = Scalar(cos(float64(i + 1) * 0.17))
  var dS = newSeq[Scalar](n)
  var dV = newSeq[Scalar](n)
  forceIsaForTests(isaScalar)
  addPS(cast[ptr UncheckedArray[Scalar]](addr dS[0]),
        cast[ptr UncheckedArray[Scalar]](addr a[0]),
        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  let sumS = sumRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]), n)
  let dotS = dotRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]),
                        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  forceIsaForTests(isa)
  doAssert activeIsa() == isa
  addPS(cast[ptr UncheckedArray[Scalar]](addr dV[0]),
        cast[ptr UncheckedArray[Scalar]](addr a[0]),
        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  doAssert approx(dS, dV, 1e-6)
  let sumV = sumRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]), n)
  let dotV = dotRangePS(cast[ptr UncheckedArray[Scalar]](addr a[0]),
                        cast[ptr UncheckedArray[Scalar]](addr b[0]), n)
  doAssert abs(sumS - sumV) < 1e-4
  doAssert abs(dotS - dotV) < 1e-4
  echo "✔ scalar/", label, " kernel parity"

block scalar_simd_parity:
  if hardwareAvx2Fma():
    parityKernels("AVX2", isaAvx2Fma)
  else:
    echo "skip AVX2 parity (no hardware)"
  if hardwareAvx512Fma():
    parityKernels("AVX512", isaAvx512Fma)
  else:
    echo "skip AVX512 parity (no hardware)"
  if hardwareNeon():
    parityKernels("NEON", isaNeon)
  else:
    echo "skip NEON parity (no hardware)"
  forceIsaForTests(detectCpuIsa())

proc gemmParity(label: string, isa: CpuIsa) =
  forceIsaForTests(isaScalar)
  var A = empty([16, 16]); A.randomUniformInPlace(-0.5, 0.5)
  var B = empty([16, 16]); B.randomUniformInPlace(-0.5, 0.5)
  let C0 = zeros([16, 16]); matmul(C0, A, B)
  forceIsaForTests(isa)
  let C1 = zeros([16, 16]); matmul(C1, A, B)
  for i in 0..<C0.numel:
    doAssert abs(C0.basePtr[i] - C1.basePtr[i]) < 2e-4 *
      max(1.0, max(abs(C0.basePtr[i]), abs(C1.basePtr[i])))
  echo "✔ GEMM scalar vs ", label, " dispatch parity"

block gemm_dispatch_parity:
  if hardwareAvx2Fma():
    gemmParity("AVX2", isaAvx2Fma)
  if hardwareAvx512Fma():
    gemmParity("AVX512", isaAvx512Fma)
  if hardwareNeon():
    gemmParity("NEON", isaNeon)
  forceIsaForTests(detectCpuIsa())

block portable_binary_note:
  when defined(avx2):
    echo "note: -d:avx2 set (bench profile); ISA still runtime-dispatched"
  else:
    echo "✔ portable compile profile (no whole-binary -mavx2/-mavx512)"

echo "ISA dispatch qualification: all tests passed"
