## Tests codec protobuf ONNX (sous-ensemble) — round-trip ModelProto.
import std/strutils
import ../src/nimml/io/onnx

proc expect(cond: bool; msg: string) =
  if not cond:
    raise newException(AssertionDefect, msg)

proc testVarintRoundTrip() =
  for v in [0'u64, 1'u64, 127'u64, 128'u64, 300'u64, high(uint32).uint64, high(uint64)]:
    var buf: seq[byte]
    writeVarint(buf, v)
    var pos = 0
    let got = readVarint(buf, pos)
    expect(got == v, "varint mismatch " & $v & " vs " & $got)
    expect(pos == buf.len, "varint leftover")

proc testSkipUnknown() =
  ## Message with only unknown field 99 (string) then known Model.ir_version.
  var buf: seq[byte]
  writeStringField(buf, 99, "ignore-me")
  writeInt64Field(buf, 1, 8) # ir_version
  # Minimal graph required by parseModelProto
  var gbuf: seq[byte]
  writeStringField(gbuf, 2, "g")
  writeMessageField(buf, 7, gbuf)
  let m = parseModelProto(buf)
  expect(m.irVersion == 8, "ir_version after skip")
  expect(m.hasGraph and m.graph.name == "g", "graph name")

proc testModelRoundTrip() =
  var m: ModelProto
  m.irVersion = 8
  m.producerName = "nimml-test"
  m.producerVersion = "0.1"
  m.opsetImport = @[OperatorSetIdProto(domain: "", version: 13)]
  m.hasGraph = true
  m.graph.name = "mlp"
  m.graph.input = @[makeValueInfo("x", [1'i64, 4])]
  m.graph.output = @[makeValueInfo("y", [1'i64, 2])]
  m.graph.initializer = @[
    makeFloatTensor("W", [4'i64, 2], [0.1'f32, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
    makeFloatTensor("B", [2'i64], [0.01'f32, -0.02])
  ]
  var gemm: NodeProto
  gemm.name = "gemm0"
  gemm.opType = "Gemm"
  gemm.inputs = @["x", "W", "B"]
  gemm.outputs = @["y"]
  gemm.attribute = @[
    AttributeProto(name: "alpha", attrType: AttrFloat, f: 1'f32),
    AttributeProto(name: "beta", attrType: AttrFloat, f: 1'f32),
    AttributeProto(name: "transB", attrType: AttrInt, i: 0)
  ]
  m.graph.node = @[gemm]

  let bytes = writeModelProto(m)
  expect(bytes.len > 20, "serialized too small")
  let m2 = parseModelProto(bytes)
  expect(m2.irVersion == 8, "ir")
  expect(m2.producerName == "nimml-test", "producer")
  expect(m2.opsetImport.len == 1 and m2.opsetImport[0].version == 13, "opset")
  expect(m2.graph.name == "mlp", "gname")
  expect(m2.graph.node.len == 1, "nodes")
  expect(m2.graph.node[0].opType == "Gemm", "op")
  expect(m2.graph.node[0].inputs == @["x", "W", "B"], "inputs")
  expect(m2.graph.initializer.len == 2, "inits")
  let w = tensorToFloats(m2.graph.initializer[0])
  expect(w.len == 8 and abs(w[0] - 0.1'f32) < 1e-6, "W floats")
  expect(m2.graph.node[0].attribute.len == 3, "attrs")
  var foundTrans = false
  for a in m2.graph.node[0].attribute:
    if a.name == "transB":
      expect(a.i == 0, "transB")
      foundTrans = true
  expect(foundTrans, "missing transB")

  # raw_data path
  var raw: seq[byte]
  for x in [1.5'f32, -2.25'f32]:
    writeFloat32(raw, x)
  var t = TensorProto(name: "r", dataType: OnnxFloat, dims: @[2'i64], rawData: raw)
  let floats = tensorToFloats(t)
  expect(floats.len == 2 and abs(floats[0] - 1.5'f32) < 1e-6, "raw_data")

proc testTruncation() =
  var raised = false
  try:
    discard parseModelProto([byte(0x08)]) # incomplete varint field start only... actually 0x08 is tag for field 1 wire 0, missing value
  except OnnxError:
    raised = true
  expect(raised, "expected OnnxError on truncated input")

proc testUnsupportedDtype() =
  var raised = false
  try:
    discard tensorToFloats(TensorProto(dataType: 2, floatData: @[1'f32]))
  except OnnxError as e:
    raised = true
    expect("FLOAT" in e.msg or "data_type" in e.msg, e.msg)
  expect(raised, "dtype check")

when isMainModule:
  testVarintRoundTrip()
  testSkipUnknown()
  testModelRoundTrip()
  testTruncation()
  testUnsupportedDtype()
  echo "test_onnx_protobuf: ok"
