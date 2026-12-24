## External analytical neural fixture, cross-checked independently by PyTorch CI.
## Every NimML variant compares its own tensors against the external baseline.
import std/[json, os, math, strutils]
import nimml
import nimml/nn/layers/attention/dense
import nimml/nn/layers/attention/online

const fixture = "tests/fixtures/neural_reference.json"
const atol = 3e-5
const rtol = 3e-5

let proofDir = getEnv("OMNITEST_PROOF_DIR")
let proofDepth = getEnv("OMNITEST_PROOF_DEPTH")
let proof = proofDir.len > 0 and proofDepth in ["2", "3"]
var summary, details: File
if proof:
  createDir(proofDir / "2")
  summary = open(proofDir / "2" / "neural-reference-cases.csv", fmWrite)
  summary.writeLine("case,checks,max_abs_error,max_tolerance_ratio,status")
  if proofDepth == "3":
    createDir(proofDir / "3")
    details = open(proofDir / "3" / "neural-reference-comparisons.csv", fmWrite)
    details.writeLine("case,tensor,index,actual,expected,abs_error,tolerance,passed")

var location = ""
var checks, total, variants: int
var maxError, maxRatio: float64

proc beginCase(label: string) =
  location = label
  checks = 0
  maxError = 0
  maxRatio = 0
  inc variants

proc endCase(status = "passed") =
  if proof:
    summary.writeLine(location, ",", checks, ",", maxError, ",", maxRatio, ",", status)
    summary.flushFile()
    if proofDepth == "3": details.flushFile()

proc readTensor(j: JsonNode): Tensor =
  var shape: seq[int]
  for d in j["shape"]: shape.add(d.getInt)
  doAssert shape.len > 0 and numel(shape) == j["data"].len
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = float32(j["data"][i].getFloat)

proc copyParams(params: seq[Tensor]; j: JsonNode) =
  doAssert params.len == j.len
  for i,p in params:
    let src = readTensor(j[i])
    doAssert p.shape == src.shape
    p.copyInto(src)

proc compare(t: Tensor; refNode: JsonNode; field: string) =
  doAssert t != nil
  var shape: seq[int]
  for d in refNode["shape"]: shape.add(d.getInt)
  doAssert t.shape == shape and t.numel == refNode["data"].len,
    location & "/" & field & ": shape mismatch"
  let tc = t.contiguous
  for i in 0..<tc.numel:
    let actual = float64(tc.basePtr[i])
    let expected = refNode["data"][i].getFloat
    let error = abs(actual-expected)
    let tol = atol + rtol*abs(expected)
    let ok = classify(actual) notin {fcNan,fcInf,fcNegInf} and error <= tol
    inc checks
    inc total
    if classify(error) notin {fcNan,fcInf,fcNegInf}:
      maxError = max(maxError,error)
      maxRatio = max(maxRatio,error/tol)
    if proof and proofDepth == "3":
      details.writeLine(location,",",field,",",i,",",actual,",",expected,",",error,",",tol,",",ord(ok))
    if not ok: endCase("failed")
    doAssert ok, location & "/" & field & "[" & $i & "]: " & $actual & " != " & $expected

proc compareList(params: seq[Tensor]; expected: JsonNode; field: string) =
  doAssert params.len == expected.len
  for i,t in params: compare(t,expected[i],field & $i)

proc precision(s: string): DensePrecision =
  case s
  of "fp32": dpFloat32
  of "fp16": dpFloat16
  of "bf16": dpBFloat16
  else: raise newException(ValueError, "unknown reference precision")

proc denseCase(c: JsonNode) =
  let e = c["expected"]
  for mode in [dmManual,dmAutograd]:
    # -1 = ordinary forward, 0 = automatic plan, positive = fixed segment.
    for span in [-1,0,1,2]:
      beginCase(c["name"].getStr & "-" & $mode & "-span" & $span)
      let a = denseMixed(4,4,precision(c["p1"].getStr),"first")
      let b = denseMixed(4,4,precision(c["p2"].getStr),"second")
      if c["tied"].getBool: tieDenseWeight(b,a)
      if c["frozen_bias"].getBool: setParameterTrainable(b.pB,false)
      let m = sequential(a,activationLayer(c["activation"].getStr),b)
      copyParams(m.params,c["params"])
      let opt = sgd(lr=float32(c["lr"].getFloat))
      configure(m,opt,lossMSE(),diffMode=mode)
      if span >= 0: enableActivationCheckpointing(m,segmentLayers=span)
      let x = readTensor(c["x"])
      let gy = readTensor(c["gy"])
      if mode == dmAutograd: x.requiresGrad = true
      let y = forward(m,x)
      compare(y,e["y"],"output")
      var dx: Tensor
      if mode == dmAutograd:
        backward(y,gy)
        dx = x.grad
      else:
        dx = backward(m,gy)
      compare(dx,e["dx"],"input_grad")
      compareList(m.grads,e["grads"],"param_grad")
      stepModelParameters(m,opt)
      compareList(m.params,e["updated"],"updated_param")
      endCase()

proc normalizationCase(c: JsonNode) =
  let e = c["expected"]
  for mode in [dmManual,dmAutograd]:
    beginCase(c["name"].getStr & "-" & $mode)
    let l = layerNorm(c["params"][0]["shape"][0].getInt,c["eps"].getFloat)
    copyParams(l.params,c["params"])
    let x = readTensor(c["x"])
    let gy = readTensor(c["gy"])
    var dx: Tensor
    if mode == dmAutograd:
      bindAutograd(l)
      x.requiresGrad = true
      let y = applyLayer(l,x)
      compare(y,e["y"],"output")
      backward(y,gy)
      dx = x.grad
    else:
      compare(forward(l,x),e["y"],"output")
      dx = backward(l,gy)
    compare(dx,e["dx"],"input_grad")
    compareList(l.grads,e["grads"],"param_grad")
    endCase()

proc attentionCase(c: JsonNode) =
  let e = c["expected"]
  for kernel in [akDense,akOnline]:
    for tile in (if kernel == akDense: @[0] else: @[1,3]):
      beginCase(c["name"].getStr & "-" & $kernel & "-tile" & $tile)
      let l = attention(c["x"]["shape"][2].getInt,c["heads"].getInt,
        c["kv_heads"].getInt,c["causal"].getBool,window=c["window"].getInt,
        kernel=kernel,tileSize=tile)
      copyParams(l.params,c["params"])
      let x = readTensor(c["x"])
      let gy = readTensor(c["gy"])
      compare(forward(l,x),e["y"],"output")
      compare(backward(l,gy),e["dx"],"input_grad")
      compareList(l.grads,e["grads"],"param_grad")
      endCase()

let data = parseFile(fixture)
doAssert data["schema"].getInt == 1 and data["cases"].len == 9
for c in data["cases"]:
  case c["kind"].getStr
  of "dense": denseCase(c)
  of "layernorm": normalizationCase(c)
  of "attention": attentionCase(c)
  else: raise newException(ValueError,"unknown neural reference case")
doAssert variants == 50 and total > 5000
if proof:
  summary.close()
  if proofDepth == "3": details.close()
echo "test_neural_reference: OK cases=", data["cases"].len, " variants=", variants, " comparisons=", total
