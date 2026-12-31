## Descripteur d'architecture + loadModel(path) rebuild.
import std/[os, math, json, tables, tempfiles]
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
  var xa = zeros([2, 4])
  var xb = zeros([2, 4])
  var ins = {"a": xa, "b": xb}.toTable
  let y1 = forward(m, ins)["output"]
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

block pool_descriptors:
  let x = empty([2,1,7,9])
  for i in 0..<x.numel: x.basePtr[i] = float32(i mod 37-19)*0.125'f32
  for mean in [false,true]:
    let layer: Layer = if mean: avgPool2d(2,3,1,2,"pool")
                       else: maxPool2d(2,3,1,2,"pool")
    let desc = describeLayer(layer)
    let rebuilt = rebuildLayer(desc)
    doAssert describeLayer(rebuilt) == desc
    doAssert (rebuilt of AvgPoolLayer) == mean
    let a = forwardCtx(layer,x)
    let b = forwardCtx(rebuilt,x)
    closeT(a.y,b.y,0)
    let g = ones(a.y.shape)
    closeT(backwardCtx(layer,a.ctx,g),backwardCtx(rebuilt,b.ctx,g),0)
    for key in ["kH","kW","sH","sW"]:
      for bad in [newJNull(),%0,%(-1),%"2",%2.5,%(int64(high(cint))+1)]:
        let broken = parseJson($desc)
        broken[key] = bad
        var rejected = false
        try: discard rebuildLayer(broken)
        except ValueError: rejected = true
        doAssert rejected
      let missing = parseJson($desc)
      missing.delete(key)
      var rejected = false
      try: discard rebuildLayer(missing)
      except ValueError: rejected = true
      doAssert rejected
  var rejected = false
  try: discard rebuildLayer(%*{"name":"legacy-without-type"})
  except ValueError: rejected = true
  doAssert rejected
  echo "OK pooling descriptors, adjoints and malformed metadata"

block pooled_sequential_roundtrip:
  let dir = createTempDir("nimml-arch-pooling-","")
  defer: removeDir(dir)
  let m = sequential(conv2d(1,2,1,1,name="conv"),activationLayer("relu","act"),
                     maxPool2d(2,2,1,2,"max"),avgPool2d(2,2,1,1,"avg"),
                     flatten("flatten"),dense(8,3,"dense"))
  let x = empty([2,1,4,7])
  for i in 0..<x.numel: x.basePtr[i] = float32(i mod 19-9)*0.1'f32
  for p in m.params: p.fill(0.1'f32)
  let path = dir / "model.safetensors"
  saveModel(m,path)
  let loaded = loadModel(path)
  doAssert architectureDesc(loaded) == architectureDesc(m)
  cmpParams(m,loaded)
  closeT(predict(m,x),predict(loaded,x),0)
  echo "OK pooled Sequential native checkpoint rebuild"

shutdownPool()
echo "test_arch_desc: OK"
