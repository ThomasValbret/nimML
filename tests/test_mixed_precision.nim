## Storage, independent narrowing oracle, compact GEMM, master-weight training.
import std/[strutils, os, tempfiles, tables, json, atomics]
import nimml

var evidence = "case,value\n"
proc record(name: string; value: int) =
  evidence.add(name & "," & $value & "\n")
proc close(a,b: float32; tol=1e-5'f32) =
  doAssert abs(a-b) <= tol*max(1.0'f32,abs(b)), $a & " != " & $b

block storage:
  static:
    doAssert sizeof(Float16) == 2 and sizeof(BFloat16) == 2
    doAssert TensorF16 is TensorOf[Float16]
    doAssert TensorBF16 is TensorOf[BFloat16]
  doAssert dtypeOf(Float16) == dtFloat16 and dtypeOf(BFloat16) == dtBFloat16
  doAssert elemSize(dtFloat16) == 2 and elemSize(dtBFloat16) == 2
  doAssert onesOf[Float16]([1])[0] == Float16(0x3c00'u16)
  doAssert onesOf[BFloat16]([1])[0] == BFloat16(0x3f80'u16)
  var x = arange(6).reshape([2,3]).transpose
  let h = x.to(Float16)
  let b = x.to(BFloat16)
  doAssert h.shape == @[3,2]
  doAssert h.to(float32)[2,1] == 5'f32
  doAssert b.to(float32)[1,1] == 4'f32
  doAssert h.to(BFloat16)[2,1] == b[2,1]
  doAssert zerosOf[Float16]([0,2]).to(float32).numel == 0
  var rejected = false
  try: h.requiresGrad = true
  except TensorError: rejected = true
  doAssert rejected
  var used: Atomic[int]
  setThreadMemoryAccount(addr used,100000)
  try:
    var hh = zerosOf[Float16]([1024])
    let halfBytes = used.load
    hh = nil
    doAssert used.load == 0
    var ff = zeros([1024])
    let floatBytes = used.load
    ff = nil
    doAssert used.load == 0 and floatBytes-halfBytes == 2048
    record("payload_bytes_saved",floatBytes-halfBytes)
  finally: clearThreadMemoryAccount()

block independent_conversion:
  var count = 0
  for line in readFile("tests/fixtures/float16_oracle.csv").splitLines:
    if line.len == 0 or line.startsWith("f32_bits"): continue
    let parts = line.split(',')
    doAssert parts.len == 3
    let bits = uint32(parseHexInt(parts[0]))
    let expectedH = uint16(parseHexInt(parts[1]))
    let expectedB = uint16(parseHexInt(parts[2]))
    let x = cast[float32](bits)
    doAssert uint16(toFloat16(x)) == expectedH, "FP16 input: " & parts[0]
    doAssert uint16(toBFloat16(x)) == expectedB, "BF16 input: " & parts[0]
    inc count
  doAssert count > 10000
  record("independent_encode_inputs",count)
  var countH = 0
  var countB = 0
  for i in 0..65535:
    let bits = uint16(i)
    let h = Float16(bits)
    let b = BFloat16(bits)
    # NaN payloads are intentionally canonicalized on narrowing.
    if (bits and 0x7fff'u16) <= 0x7c00'u16:
      doAssert toFloat16(toFloat32(h)) == h
      inc countH
    if (bits and 0x7fff'u16) <= 0x7f80'u16:
      doAssert toBFloat16(toFloat32(b)) == b
      inc countB
  doAssert cast[uint32](toFloat32(Float16(0x0001'u16))) == 0x33800000'u32
  doAssert cast[uint32](toFloat32(Float16(0x8000'u16))) == 0x80000000'u32
  doAssert cast[uint32](toFloat32(BFloat16(0x0001'u16))) == 0x00010000'u32
  record("fp16_non_nan_roundtrips",countH)
  record("bf16_non_nan_roundtrips",countB)

block reduced_gemm:
  let a = arange(6).reshape([3,2]).transpose
  let b = arange(6).reshape([3,2])
  let h = matmulReduced(a.to(Float16),b.to(BFloat16))
  doAssert h.shape == @[2,2]
  doAssert h[0,0] == 20 and h[0,1] == 26 and h[1,0] == 26 and h[1,1] == 35
  let h2 = matmulReduced(a.to(Float16),b)
  for i in 0..<4: doAssert h.basePtr[i] == h2.basePtr[i]
  let h3 = matmulReduced(b.to(Float16).transpose,b.to(Float16))
  for i in 0..<4: doAssert h.basePtr[i] == h3.basePtr[i]
  doAssert matmulReduced(zerosOf[Float16]([2,0]),zeros([0,3])).shape == @[2,3]
  var rejected = false
  try: discard matmulReduced(a.to(Float16),zeros([2,1]))
  except TensorError: rejected = true
  doAssert rejected
  record("gemm_strided_and_empty",1)

block dense_modes:
  for precision in [dpFloat16,dpBFloat16]:
    let d = denseMixed(1,1,precision)
    d.W[0,0] = 2.003'f32
    d.b[0] = 0.125'f32
    let x = full([1,1],1.0006'f32)
    let expectedX = if precision == dpFloat16: 1.0009765625'f32 else: 1.0'f32
    let expectedW = if precision == dpFloat16: 2.00390625'f32 else: 2.0'f32
    let a = forwardCtx(d,x)
    close(a.y[0,0],expectedX*expectedW+0.125'f32)
    # Cache belongs to the forward invocation; mutation of source tensor
    # after packing must not affect its STE gradient.
    x[0,0] = 3
    let b = forwardCtx(d,x)
    let g = full([1,1],0.5'f32)
    close(backwardCtx(d,a.ctx,g)[0,0],expectedW*0.5'f32)
    close(backwardCtx(d,b.ctx,g)[0,0],expectedW*0.5'f32)
    close(d.grads[0][0,0],(expectedX+3'f32)*0.5'f32)
    close(d.grads[1][0],1)
    doAssert d.W[0,0] == 2.003'f32
    for mode in [dmManual,dmAutograd]:
      let l = denseMixed(1,1,precision)
      l.W[0,0] = 1
      let m = sequential(l)
      let opt = sgd(lr=1e-5'f32)
      let scaler = lossScaler(initial=8,growthInterval=1,maxScale=16)
      let r = trainMixedStep(m,ones([1,1]),zeros([1,1]),lossMSE(),opt,scaler,mode)
      doAssert r.stepped and r.loss == 1 and r.scaleUsed == 8 and r.nextScale == 16
      close(l.W[0,0],0.99998'f32,1e-7'f32)
      doAssert l.W[0,0] != 1 and opt.t == 1
      if precision == dpFloat16: doAssert toFloat32(toFloat16(l.W[0,0])) == 1
      else: doAssert toFloat32(toBFloat16(l.W[0,0])) == 1
      doAssert l.grads[0][0,0] == 0
  record("dense_precision_and_diff_modes",4)

block dense_native_parity:
  # Exercise the actual compact forward, dW and dX calls above SIMD width.
  let referenceCtx = newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let nativeCtx = newExecutionContext(threads=1,backend=backendAuto,deterministic=true)
  try:
    for precision in [dpFloat16,dpBFloat16]:
      let d1 = denseMixed(67,19,precision)
      let d2 = denseMixed(67,19,precision)
      let x = empty([17,67])
      let gy = empty([17,19])
      for i in 0..<d1.W.numel:
        d1.W.basePtr[i]=float32(i mod 71-35)/31
        d2.W.basePtr[i]=d1.W.basePtr[i]
      for i in 0..<x.numel: x.basePtr[i]=float32(i mod 59-29)/13
      for i in 0..<gy.numel: gy.basePtr[i]=float32(i mod 43-21)/19
      var y1,y2,dx1,dx2: Tensor
      withContext(referenceCtx):
        let f=forwardCtx(d1,x)
        y1=f.y
        dx1=backwardCtx(d1,f.ctx,gy)
        doAssert lastReducedContractionStats().nativeCells==0
      withContext(nativeCtx):
        let f=forwardCtx(d2,x)
        y2=f.y
        let stats=lastReducedContractionStats()
        if stats.isa != isaScalar: doAssert stats.nativeCells>0
        dx2=backwardCtx(d2,f.ctx,gy)
      for pair in [(y1,y2),(dx1,dx2),(d1.grads[0],d2.grads[0])]:
        for i in 0..<pair[0].numel:
          doAssert cast[uint32](pair[0].basePtr[i])==cast[uint32](pair[1].basePtr[i])
      # Bias reduction is a separate legacy operation; allow its own order.
      for i in 0..<19: close(d1.grads[1][i],d2.grads[1][i])
    record("native_dense_forward_dx_dw_parity",2)
  finally:
    shutdown(referenceCtx)
    shutdown(nativeCtx)

block overflow_skip:
  for mode in [dmManual,dmAutograd]:
    let l = denseMixed(1,1,dpFloat16)
    l.W[0,0] = 1
    let m = sequential(l)
    let opt = adam()
    let scaler = lossScaler(initial=3e38'f32,maxScale=3e38'f32)
    let r = trainMixedStep(m,ones([1,1]),full([1,1],-1),lossMSE(),opt,scaler,mode)
    doAssert r.loss == 4 and not r.stepped and r.nextScale == 1.5e38'f32
    doAssert l.W[0,0] == 1 and l.b[0] == 0
    doAssert opt.t == 0 and opt.stateM.len == 0 and opt.stateV.len == 0
    doAssert l.grads[0][0,0] == 0
  record("nonfinite_gradient_skip",2)

block shared_mixed_graph:
  for mode in [dmManual,dmAutograd]:
    let first = denseMixed(1,1,dpFloat16,"first")
    let second = denseMixed(1,1,dpBFloat16,"second")
    first.W[0,0] = 1
    tieDenseWeight(second,first)
    setParameterTrainable(first.pB,false)
    setParameterTrainable(second.pB,false)
    let builder = graph("tied mixed")
    let x = builder.input("x")
    discard builder.output(builder.node(first,x),"a")
    discard builder.output(builder.node(second,x),"b")
    let m = build(builder)
    let o = sgd(lr=0.1'f32)
    let inputs = toTable([("x",ones([1,1]))])
    let targets = toTable([("a",zeros([1,1])),("b",zeros([1,1]))])
    let objectives = toTable([("a",graphObjective(lossMSE())),("b",graphObjective(lossMSE()))])
    let r = trainGraphStep(m,inputs,targets,objectives,o,mode)
    doAssert r.totalLoss == 2 and o.t == 1
    close(first.W[0,0],0.6'f32)
    doAssert first.W == second.W and first.b[0] == 0 and second.b[0] == 0
  record("mixed_tied_graph_unique_update",2)

block graph_checkpoint:
  let d = denseMixed(1,1,dpBFloat16,"mixed")
  d.W[0,0] = 1.003'f32
  let g = graph("mixed-graph")
  let x = g.input("x")
  let a = g.node(d,x)
  discard g.output(a,"y")
  let m = build(g)
  let path = createTempDir("nimml-mixed-","")
  try:
    let f = path / "model.safetensors"
    let before = forward(m,ones([1,1]))
    saveModel(m,f)
    let loaded = loadModel(f)
    doAssert DenseLayer(loaded.layers[0]).densePrecision == dpBFloat16
    doAssert DenseLayer(loaded.layers[0]).W[0,0] == 1.003'f32
    doAssert forward(loaded,ones([1,1]))[0,0] == before[0,0]
    let wrong = dense(1,1,"mixed")
    wrong.W[0,0] = 9
    let wrongGraph = graph("mixed-graph")
    let wx = wrongGraph.input("x")
    discard wrongGraph.output(wrongGraph.node(wrong,wx),"y")
    var rejected = false
    try: loadModel(build(wrongGraph),f)
    except ValueError: rejected = true
    doAssert rejected and wrong.W[0,0] == 9
  finally: removeDir(path)
  record("checkpoint_precision_master_roundtrip",1)

let proofDir = getEnv("OMNITEST_PROOF_DIR")
if proofDir.len > 0 and getEnv("OMNITEST_PROOF_DEPTH") in ["2","3"]:
  writeFile(proofDir / "2" / "mixed-precision-observations.csv",evidence)
echo evidence
echo "test_mixed_precision: OK"
