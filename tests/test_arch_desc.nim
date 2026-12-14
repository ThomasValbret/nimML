## Descripteur d'architecture + loadModel(path) rebuild.
import std/[os, math, json, tables]
import nimml
import nimml/nn/architectures/mlp
import nimml/nn/architectures/rnn
import nimml/nn/architectures/cnn
import nimml/nn/architectures/transformer/[blocks, models]
import nimml/train/lm_fit

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    doAssert abs(a.basePtr[i] - b.basePtr[i]) <=
      tol + 1e-5'f32 * max(abs(a.basePtr[i]), abs(b.basePtr[i]))

proc cmpParams(a, b: Model) =
  doAssert a.params.len == b.params.len
  for i in 0..<a.params.len:
    closeT(a.params[i], b.params[i])

block rebuild_mlp:
  setGlobalSeed(1)
  let m = mlp([4, 8, 2], daRelu, daNone)
  for p in m.params: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_arch_mlp"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveModel(m, path)
  let m2 = loadModel(path)
  doAssert m2.name == "mlp"
  cmpParams(m, m2)
  echo "OK rebuild mlp"

block rebuild_sequential_gru:
  setGlobalSeed(2)
  let m = sequenceClassifier(3, 5, 2, rkGru)
  for p in m.params: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_arch_gru"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveModel(m, path)
  let m2 = loadModel(path)
  cmpParams(m, m2)
  echo "OK rebuild gru sequential"

block rebuild_tiny_vision:
  setGlobalSeed(3)
  let cnn = tinyVisionCnn(1, 4, inH = 16, inW = 16)
  let m = sequential(Layer(cnn))
  m.name = "tinyVision"
  for p in m.params: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_arch_cnn"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveModel(m, path)
  let m2 = loadModel(path)
  cmpParams(m, m2)
  echo "OK rebuild tinyVisionCnn"

block rebuild_language_model:
  setGlobalSeed(4)
  let cfg = transformerConfig(16, 2, 32, causal = true)
  let lm = languageModel(32, 8, 1, cfg)
  let m = languageModelModel(lm)
  for p in m.params:
    if p != nil: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_arch_lm"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveModel(m, path)
  let m2 = loadModel(path)
  cmpParams(m, m2)
  echo "OK rebuild languageModel"

block graph_roundtrip:
  setGlobalSeed(9)
  let enc = dense(4, 3, "enc")
  let g = graph("siam")
  let a = g.input("a")
  let b = g.input("b")
  let za = g.node(enc, a, name = "enc_a")
  let zb = g.node(enc, b, name = "enc_b")
  discard g.output(g.add(za, zb, name = "sum"), "output")
  let m = build(g)
  assignGraphStableKeys(m)
  for p in m.params: p.randomNormalInPlace()
  let desc = architectureDesc(m)
  doAssert desc["kind"].getStr() == "graph"
  doAssert desc["graphSchema"].getInt() == 1
  doAssert desc["layers"].len == 1
  doAssert desc["inputs"].len == 2
  doAssert desc["outputs"].len == 1
  let m2 = rebuildFromDesc(desc)
  doAssert not m2.isSequential
  doAssert m2.layers.len == 1
  # Same topology: forward shapes match
  var xa = zeros([2, 4])
  var xb = zeros([2, 4])
  var ins = {"a": xa, "b": xb}.toTable
  let y1 = forward(m, ins)["output"]
  # Copy weights
  for i in 0..<m.params.len:
    m2.params[i].copyInto(m.params[i])
  let y2 = forward(m2, ins)["output"]
  doAssert y1.shape == y2.shape
  for i in 0..<y1.numel:
    doAssert abs(y1.basePtr[i] - y2.basePtr[i]) < 1e-5'f32
  echo "OK graph rebuild roundtrip"

block graph_desc_incomplete_fails:
  var raised = false
  try:
    discard rebuildFromDesc(%*{"kind": "graph", "nodes": []})
  except ValueError:
    raised = true
  doAssert raised
  echo "OK graph incomplete fails"

block dropout_activation_roundtrip:
  setGlobalSeed(5)
  let m = sequential(dense(3, 4), activationLayer("relu"), dropoutLayer(0.25'f32),
                     dense(4, 1))
  for p in m.params: p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_arch_drop"
  if dirExists(dir): removeDir(dir)
  createDir(dir)
  let path = dir / "m.safetensors"
  saveModel(m, path)
  let m2 = loadModel(path)
  cmpParams(m, m2)
  echo "OK dropout+activation"

shutdownPool()
echo "test_arch_desc: OK"
