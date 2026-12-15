## Tests import ONNX → Model (sous-ensemble) + rejet ops non supportés.
import std/strutils
import ../src/nimml/io/onnx
import ../src/nimml/core/tensor
import ../src/nimml/nn/model

proc expect(cond: bool; msg: string) =
  if not cond:
    raise newException(AssertionDefect, msg)

proc makeMlpBytes(): seq[byte] =
  ## x[1,4] -Gemm-> h[1,3] -Relu-> y[1,3]
  var m: ModelProto
  m.irVersion = 8
  m.producerName = "nimml-test"
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.name = "mlp"
  m.graph.input = @[makeValueInfo("x", [1'i64, 4])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 3])]
  # W [4,3], B [3]
  m.graph.initializer = @[
    makeFloatTensor("W", [4'i64, 3], [
      1'f32, 0, 0,
      0, 1, 0,
      0, 0, 1,
      0, 0, 0
    ]),
    makeFloatTensor("B", [3'i64], [0.5'f32, -0.5, 0.25])
  ]
  var gemm = NodeProto(
    name: "gemm0", opType: "Gemm",
    inputs: @["x", "W", "B"], outputs: @["h"],
    attribute: @[
      AttributeProto(name: "alpha", attrType: AttrFloat, f: 1'f32),
      AttributeProto(name: "beta", attrType: AttrFloat, f: 1'f32),
      AttributeProto(name: "transB", attrType: AttrInt, i: 0)
    ])
  var relu = NodeProto(
    name: "relu0", opType: "Relu",
    inputs: @["h"], outputs: @["y"])
  m.graph.node = @[gemm, relu]
  writeModelProto(m)

proc testImportMlp() =
  let model = importOnnxModel(makeMlpBytes())
  expect(model.graph != nil, "expected graph model")
  expect(model.layers.len >= 2, "layers")
  eval(model)
  var x = zeros([1, 4])
  x.basePtr[0] = 1.0
  x.basePtr[1] = 2.0
  x.basePtr[2] = -3.0
  let y = forward(model, x)
  expect(y.shape == @[1, 3], "out shape " & $y.shape)
  # h = xW+b = [1,2,-3,0]*W + b → first row of W is e1 → [1,2,-3]+b = [1.5, 1.5, -2.75]
  # after relu: [1.5, 1.5, 0]
  expect(abs(y.basePtr[0] - 1.5'f32) < 1e-5, "y0=" & $y.basePtr[0])
  expect(abs(y.basePtr[1] - 1.5'f32) < 1e-5, "y1")
  expect(abs(y.basePtr[2] - 0'f32) < 1e-5, "y2")

proc testRejectUnsupported() =
  var m: ModelProto
  m.irVersion = 8
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.name = "bad"
  m.graph.input = @[makeValueInfo("x", [1'i64, 2])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 2])]
  m.graph.node = @[NodeProto(
    name: "lstm", opType: "LSTM",
    inputs: @["x"], outputs: @["y"])]
  let bytes = writeModelProto(m)
  var raised = false
  try:
    discard importOnnxModel(bytes)
  except OnnxError as e:
    raised = true
    expect("unsupported operator" in e.msg, e.msg)
    expect("LSTM" in e.msg, e.msg)
  expect(raised, "expected OnnxError")

proc testSoftmaxImport() =
  var m: ModelProto
  m.irVersion = 8
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.name = "sm"
  m.graph.input = @[makeValueInfo("x", [1'i64, 3])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 3])]
  m.graph.node = @[NodeProto(
    name: "s0", opType: "Softmax",
    inputs: @["x"], outputs: @["y"],
    attribute: @[AttributeProto(name: "axis", attrType: AttrInt, i: -1)])]
  let model = importOnnxModel(writeModelProto(m))
  var x = zeros([1, 3])
  x.basePtr[0] = 1.0
  x.basePtr[1] = 2.0
  x.basePtr[2] = 3.0
  let y = forward(model, x)
  var s = y.basePtr[0] + y.basePtr[1] + y.basePtr[2]
  expect(abs(s - 1'f32) < 1e-5, "softmax sum")

proc testReshapeImport() =
  var m: ModelProto
  m.irVersion = 8
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.name = "rs"
  m.graph.input = @[makeValueInfo("x", [1'i64, 6])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 2, 3])]
  m.graph.initializer = @[
    makeInt64Tensor("shape", [3'i64], [1'i64, 2, 3])
  ]
  m.graph.node = @[NodeProto(
    name: "r0", opType: "Reshape",
    inputs: @["x", "shape"], outputs: @["y"])]
  let model = importOnnxModel(writeModelProto(m))
  let y = forward(model, zeros([1, 6]))
  expect(y.shape == @[1, 2, 3], $y.shape)

when isMainModule:
  testImportMlp()
  testRejectUnsupported()
  testSoftmaxImport()
  testReshapeImport()
  # Keep protobuf suite green after INT64 additions
  echo "test_onnx_import: ok"

proc testPoolDefaultStride() =
  var m: ModelProto
  m.irVersion = 8
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.input = @[makeValueInfo("x", [1'i64, 1, 3, 3])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 1, 2, 2])]
  m.graph.node = @[NodeProto(opType: "MaxPool", inputs: @["x"], outputs: @["y"],
    attribute: @[AttributeProto(name: "kernel_shape", attrType: AttrInts, ints: @[2'i64, 2])])]
  let model = importOnnxModel(writeModelProto(m))
  let x = zeros([1, 1, 3, 3])
  for i in 0..<9: x.basePtr[i] = float32(i)
  let y = forward(model, x)
  expect(y.shape == @[1, 1, 2, 2], "ONNX default stride must be 1")
  expect(y.basePtr[3] == 8'f32, "maxpool last output")

proc testOldSoftmaxRejected() =
  var m: ModelProto
  m.irVersion = 8
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 11)]
  m.hasGraph = true
  m.graph.input = @[makeValueInfo("x", [1'i64, 3])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 3])]
  m.graph.node = @[NodeProto(opType: "Softmax", inputs: @["x"], outputs: @["y"])]
  var rejected = false
  try: discard importOnnxModel(writeModelProto(m))
  except OnnxError: rejected = true
  expect(rejected, "opset 11 Softmax semantics differ")

when isMainModule:
  testPoolDefaultStride()
  testOldSoftmaxRejected()
  echo "ONNX compatibility regressions: OK"
