## INT8 packed SIMD output tile and four-row kernel qualification.
import std/math
import nimml

proc packedLayer(inF,outF: int): QuantLinearLayer =
  var weights = newSeq[int8](inF*outF)
  for i in 0..<weights.len: weights[i] = int8((i*37+i div 17) mod 256-128)
  var scales = newSeq[Scalar](outF)
  let bias = empty([outF])
  for j in 0..<outF:
    scales[j] = Scalar(0.0001+float64(j mod 7)*0.00001)
    bias.basePtr[j] = Scalar(j mod 13-6)*0.001
  quantLinearFromPacked(inF,outF,8,move(weights),@[],move(scales),bias)

proc evaluate(q: QuantLinearLayer; x: Tensor; backend: BackendKind; threads: int): Tensor =
  let ctx = newExecutionContext(threads=threads,backend=backend)
  withContext(ctx): result = forward(q,x)
  shutdown(ctx)

proc exactAvx2() =
  if not hardwareAvx2Fma():
    # Unsupported ISA must resolve safely to the established scalar path.
    let q = packedLayer(257,259)
    let x = empty([5,257]); x.randomUniformInPlace(-2,2)
    doAssert resolveBackend(backendAvx2) == isaScalar
    let a = evaluate(q,x,backendAvx2,1)
    let b = evaluate(q,x,backendScalar,1)
    for i in 0..<a.numel: doAssert a.basePtr[i] == b.basePtr[i]
    echo "AVX2 unsupported: scalar fallback OK"
    return
  for (inf,outf) in [(31,31),(32,32),(33,35),(65,97),(128,129),(128,512),(257,259),(768,130),(768,770)]:
    let q = packedLayer(inf,outf)
    for rows in [1,2,3,4,5,7,8,17]:
      let x = empty([rows,1,inf])
      x.randomUniformInPlace(-2,2)
      # Severe cancellation and mixed exponents: equality to sequential
      # scalar reference, not merely a typical tolerance on random data.
      if inf>=33:
        x.basePtr[0] = 1e20'f32
        x.basePtr[1] = 1e-20'f32
        x.basePtr[2] = -1e20'f32
        x.basePtr[3] = 1e-38'f32
        x.basePtr[4] = -7.0'f32
      let oracle = evaluate(q,x,backendScalar,1)
      for threads in [1,min(4,cpuProfileBudget())]:
        let actual = evaluate(q,x,backendAvx2,threads)
        doAssert actual.shape == oracle.shape
        for j in 0..<actual.numel:
          doAssert cast[uint32](actual.basePtr[j]) == cast[uint32](oracle.basePtr[j]),
            "AVX2 exact mismatch at " & $inf & "x" & $outf & " row count " & $rows & " offset " & $j
      # Packed only, unchanged storage, no auxiliary representations.
      doAssert q.codes.len == 0 and q.packedI8.len == inf*outf
      doAssert quantizedStorageBytes(q) == inf*outf+2*outf*sizeof(Scalar)
  # Non-contiguous view followed by contiguous copy in public forward.
  let q = packedLayer(768,130)
  let x = empty([768,7]); x.randomUniformInPlace(-2,2)
  let v = transpose(x)
  let a = evaluate(q,v,backendAvx2, min(4,cpuProfileBudget()))
  let b = evaluate(q,v,backendScalar,1)
  for i in 0..<a.numel: doAssert a.basePtr[i] == b.basePtr[i]
  echo "AVX2 packed exact parity OK"

proc quadParity() =
  if not hardwareAvx512Fma(): return
  for (inf,outf) in [(255,257),(256,256),(257,259),(768,769),(1024,769),(1025,4097),(3072,768)]:
    let q = packedLayer(inf,outf)
    for rows in [1,2,3,4,5,6,7,8,9,17]:
      let x = empty([rows,inf]); x.randomUniformInPlace(-2,2)
      for threads in [1,min(4,cpuProfileBudget())]:
        let ctx = newExecutionContext(threads=threads,backend=backendAvx512)
        withContext(ctx):
          let actual = forward(q,x)
          for i in 0..<rows:
            let sing = forward(q,x.slice(0,i,i+1))
            for j in 0..<outf:
              let a = actual.basePtr[i*outf+j]; let b = sing.basePtr[j]
              doAssert abs(a-b) <= 2e-6'f32*(1+max(abs(a),abs(b))), "AVX512 quad parity"
        shutdown(ctx)
  # Scoped budgets matter: mono kernel may be used inside a larger context.
  let q = packedLayer(768,769)
  let x = empty([7,768]); x.randomUniformInPlace(-2,2)
  let ctx = newExecutionContext(threads=min(4,cpuProfileBudget()),backend=backendAvx512)
  withContext(ctx):
    let many = forward(q,x)
    withThreadBudget(1):
      let one = forward(q,x)
      for j in 0..<one.numel:
        doAssert abs(one.basePtr[j]-many.basePtr[j]) <=
          2e-6'f32*(1+max(abs(one.basePtr[j]),abs(many.basePtr[j])))
  shutdown(ctx)
  echo "AVX512 quad parity OK"

setGlobalSeed(20261219)
exactAvx2()
quadParity()
echo "INT8 tiled qualification OK"
