## Descripteur d'architecture + loadModel(path) rebuild.
import std/[os, math, json]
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

block unknown_kind_clean_fail:
  var raised = false
  try:
    discard rebuildFromDesc(%*{"kind": "graph", "nodes": []})
  except ValueError:
    raised = true
  doAssert raised
  echo "OK unknown graph kind"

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
