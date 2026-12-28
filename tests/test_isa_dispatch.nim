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

proc pointwiseTails(isa: CpuIsa; lanes:int) =
  # Include lengths on either side of two vector boundaries. Check the
  # entire backing array after each call, including exact input aliases.
  type Storage = array[106,Scalar]
  template ptrAt(a:untyped; i=1):untyped =
    cast[ptr UncheckedArray[Scalar]](addr a[i])
  var a,b,initial:Storage
  for j in 0..<a.len:
    a[j]=Scalar(j mod 31-15)/Scalar(13)
    b[j]=Scalar(j mod 11-5)/Scalar(7)
    initial[j]=Scalar(j mod 13-6)/Scalar(11)
  a[1]=Scalar(-0.0)
  a[3]=cast[float32](1'u32)
  b[2]=Scalar(-0.0)
  forceIsaForTests(isa)
  defer:forceIsaForTests(detectCpuIsa())
  for n in 0..2*lanes+1:
    for mode in 0..3:
      for alias in 0..2:
        var actual=case alias
          of 0:initial
          of 1:a
          else:b
        var expected=actual
        for i in 1..n:
          expected[i]=case mode
            of 0:a[i]+b[i]
            of 1:a[i]-b[i]
            of 2:a[i]*b[i]
            else:Scalar(-0.75)*a[i]
        let pa=if alias==1:ptrAt(actual) else:ptrAt(a)
        let pb=if alias==2:ptrAt(actual) else:ptrAt(b)
        case mode
        of 0:addPS(ptrAt(actual),pa,pb,n)
        of 1:subPS(ptrAt(actual),pa,pb,n)
        of 2:mulPS(ptrAt(actual),pa,pb,n)
        else:scalePS(ptrAt(actual),pa,Scalar(-0.75),n)
        doAssert equalMem(addr actual,addr expected,sizeof(Storage))
    var actual=initial
    var expected=initial
    for r in 0..<3:
      for j in 0..<n:expected[1+r*n+j]+=b[1+j]
    addBiasRowsPS(ptrAt(actual),ptrAt(b),3,n)
    doAssert equalMem(addr actual,addr expected,sizeof(Storage))
    for r in 0..<3:
      for j in 0..<n:expected[1+j]+=a[1+r*n+j]
    addBiasRowsGradPS(ptrAt(actual),ptrAt(a),3,n)
    doAssert equalMem(addr actual,addr expected,sizeof(Storage))
  # Partial overlap of a raw tail uses the forward scalar semantics.
  for n in 2..<lanes:
    var actual=initial
    var expected=initial
    for j in 1..n:expected[j+1]=expected[j]+b[j]
    addPS(ptrAt(actual,2),ptrAt(actual),ptrAt(b),n)
    doAssert equalMem(addr actual,addr expected,sizeof(Storage))
  # Include every right-edge offset and both sides of the height gate.
  # A nonzero starting gradient and cancellation expose reassociation.
  type Rows = array[6*65+2,Scalar]
  var src,dst,want:Rows
  for j in 0..<src.len:src[j]=Scalar(j mod 17-8)/Scalar(9)
  for n in 1..4*lanes+1:
    for height in [0,1,2,3,4,5,6]:
      for j in 0..<dst.len:dst[j]=Scalar(j mod 19-9)/Scalar(5)
      want=dst
      for r in 0..<height:
        for j in 0..<n:want[1+r*n+j]+=src[1+j]
      addBiasRowsPS(ptrAt(dst),ptrAt(src),height,n)
      doAssert equalMem(addr dst,addr want,sizeof(Rows))
      var gy=src
      if height>=3:
        for j in 1..n:
          gy[j]=Scalar(1e20)
          gy[j+n]=Scalar(-1e20)
          gy[j+2*n]=Scalar(j)
      for r in 0..<height:
        for j in 0..<n:want[1+j]+=gy[1+r*n+j]
      addBiasRowsGradPS(ptrAt(dst),ptrAt(gy),height,n)
      doAssert equalMem(addr dst,addr want,sizeof(Rows))
    # Exact raw aliases must retain the old sequential row semantics.
    dst=src
    want=src
    for r in 0..<4:
      for j in 1..n:want[r*n+j]+=want[j]
    addBiasRowsPS(ptrAt(dst),ptrAt(dst),4,n)
    doAssert equalMem(addr dst,addr want,sizeof(Rows))
    for r in 0..<4:
      for j in 1..n:want[j]+=want[r*n+j]
    addBiasRowsGradPS(ptrAt(dst),ptrAt(dst),4,n)
    doAssert equalMem(addr dst,addr want,sizeof(Rows))
  echo "✔ pointwise tails, aliases, bias and gradients ",isa

  # Disjoint rows, cancellation, and a bias view of the second row.
  # Include both sides of the width and working-set limits.
  type Wide = array[9*1025+3,Scalar]
  var input,actual,expected:Wide
  for n in [32,33,39,48,55,63,64,65,71,79,80,95,96,109,112,127,128,
            129,143,161,191,223,255,256,257,511,512,513,768,1023,1024,1025]:
    for height in [1,2,3,4,9]:
      for i in 0..<actual.len:
        actual[i]=Scalar(i mod 37-18)/Scalar(13)
        input[i]=Scalar(i mod 17-8)/Scalar(9)
      expected=actual
      for r in 0..<height:
        for j in 1..n:expected[r*n+j]+=input[j+1]
      addBiasRowsPS(ptrAt(actual),ptrAt(input,2),height,n)
      doAssert equalMem(addr actual,addr expected,sizeof(Wide))
      for j in 1..n:
        input[j+1]=Scalar(1e20)
        input[n+j+1]=Scalar(-1e20)
        input[2*n+j+1]=Scalar(j)
      for r in 0..<height:
        for j in 1..n:expected[j]+=input[1+r*n+j]
      addBiasRowsGradPS(ptrAt(actual),ptrAt(input,2),height,n)
      doAssert equalMem(addr actual,addr expected,sizeof(Wide))
    for offset in [0,n]:
      actual=input
      expected=input
      for r in 0..<4:
        for j in 1..n:expected[r*n+j]+=expected[offset+j]
      addBiasRowsPS(ptrAt(actual),ptrAt(actual,offset+1),4,n)
      doAssert equalMem(addr actual,addr expected,sizeof(Wide))
      for r in 0..<4:
        for j in 1..n:expected[offset+j]+=expected[r*n+j]
      addBiasRowsGradPS(ptrAt(actual,offset+1),ptrAt(actual),4,n)
      doAssert equalMem(addr actual,addr expected,sizeof(Wide))
  echo "✔ wide bias, gradient order and overlapping rows ",isa

if hardwareAvx2Fma():pointwiseTails(isaAvx2Fma,8)
if hardwareAvx512Fma():pointwiseTails(isaAvx512Fma,16)
if hardwareNeon():pointwiseTails(isaNeon,4)
pointwiseTails(isaScalar,4)

block portable_binary_note:
  when defined(avx2):
    echo "note: -d:avx2 set (bench profile); ISA still runtime-dispatched"
  else:
    echo "✔ portable compile profile (no whole-binary -mavx2/-mavx512)"

echo "ISA dispatch qualification: all tests passed"
