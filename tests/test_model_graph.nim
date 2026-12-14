## G1–G3: graph builder, merges, multi I/O, shared-weight grad checks.
import std/[math, tables]
import nimml
import nimml/nn/layers/linear as denseLayers

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)),
    $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    close(ac.basePtr[i], bc.basePtr[i], tol)

proc fillSin(t: Tensor, scale = 0.1'f32) =
  for i in 0..<t.numel:
    t.basePtr[i] = Scalar(scale * float32(sin(float64(i + 1))))

block build_linear_chain:
  let d1 = denseLayers.dense(4, 3, "d1")
  let d2 = denseLayers.dense(3, 2, "d2")
  let g = graph("chain")
  let x = g.input("input")
  let h = g.node(d1, x, name = "h")
  let y = g.node(d2, h, name = "y")
  discard g.output(y)
  let m = build(g)
  doAssert not m.isSequential
  doAssert m.layers.len == 2
  doAssert m.graph.nodes.len == 4
  doAssert m.graph.inputs.len == 1 and m.graph.outputs.len == 1
  echo "OK build linear chain"

block reject_cycle:
  let d = denseLayers.dense(2, 2, "d")
  let g = graph("cyc")
  let x = g.input("input")
  # Cannot express a true cycle with the builder API without rewiring;
  # compile a handcrafted CompiledGraph-equivalent via duplicate pred hack:
  # use two nodes where second feeds first by mutating after — builder seals
  # preds at add time, so instead check duplicate name + nil layer + bad port.
  var raised = false
  try:
    discard g.node(d, x, name = "a")
    discard g.node(d, x, name = "a")
  except ValueError:
    raised = true
  doAssert raised, "expected duplicate name error"
  echo "OK reject duplicate name"

block reject_nil_layer:
  let g = graph("nil")
  let x = g.input("input")
  var raised = false
  try:
    discard g.node(nil, x, name = "bad")
  except ValueError:
    raised = true
  doAssert raised
  echo "OK reject nil layer"

block reject_no_output:
  let d = denseLayers.dense(2, 2, "d")
  let g = graph("noout")
  let x = g.input("input")
  discard g.node(d, x, name = "h")
  var raised = false
  try:
    discard build(g)
  except ValueError:
    raised = true
  doAssert raised
  echo "OK reject no output"

block reject_unreachable:
  ## Two inputs; only one feeds the output → the other is unused.
  let d = denseLayers.dense(2, 2, "d")
  let g = graph("unreach")
  let a = g.input("a")
  discard g.input("b")
  let h = g.node(d, a, name = "h")
  discard g.output(h)
  var raised = false
  try:
    discard build(g)
  except ValueError:
    raised = true
  doAssert raised
  echo "OK reject unreachable input"

block forward_matches_sequential:
  setGlobalSeed(11)
  let d1 = denseLayers.dense(5, 4, "d1")
  let d2 = denseLayers.dense(4, 3, "d2")
  # Clone weights into a second pair for Sequential with identical init.
  setGlobalSeed(11)
  let s1 = denseLayers.dense(5, 4, "d1")
  let s2 = denseLayers.dense(4, 3, "d2")

  let g = graph("parity")
  let xin = g.input("input")
  let h = g.node(d1, xin)
  let y = g.node(d2, h)
  discard g.output(y)
  let mg = build(g)
  let ms = sequential(s1, s2)

  var x = empty([3, 5])
  fillSin(x, 0.15'f32)
  let yg = forward(mg, x)
  let ys = forward(ms, x)
  closeT(yg, ys)
  echo "OK forward graph == sequential"

block backward_matches_sequential:
  setGlobalSeed(21)
  let d1 = denseLayers.dense(5, 4, "d1")
  let d2 = denseLayers.dense(4, 3, "d2")
  setGlobalSeed(21)
  let s1 = denseLayers.dense(5, 4, "d1")
  let s2 = denseLayers.dense(4, 3, "d2")

  let g = graph("bwd")
  let xin = g.input("input")
  discard g.output(g.node(d2, g.node(d1, xin)))
  let mg = build(g)
  let ms = sequential(s1, s2)

  var x = empty([2, 5])
  fillSin(x, 0.2'f32)
  let gy = ones([2, 3])

  zeroModelGrads(mg)
  discard forward(mg, x)
  let dxg = backward(mg, gy)

  zeroModelGrads(ms)
  discard forward(ms, x)
  let dxs = backward(ms, gy)

  closeT(dxg, dxs, 1e-4'f32)
  closeT(mg.grads[0], ms.grads[0], 1e-4'f32)
  closeT(mg.grads[1], ms.grads[1], 1e-4'f32)
  closeT(mg.grads[2], ms.grads[2], 1e-4'f32)
  closeT(mg.grads[3], ms.grads[3], 1e-4'f32)
  echo "OK backward graph == sequential"

block unique_layers_when_shared:
  let enc = denseLayers.dense(3, 3, "enc")
  let g = graph("share")
  let a = g.input("input")
  # Same layer twice in a chain (unusual but legal for G1 uniqueness).
  let h1 = g.node(enc, a, name = "n0")
  let h2 = g.node(enc, h1, name = "n1")
  discard g.output(h2)
  let m = build(g)
  doAssert m.layers.len == 1
  doAssert m.layers[0] == enc
  echo "OK unique layers shared instance"

block sequential_untouched:
  let m = sequential(denseLayers.dense(2, 2), denseLayers.dense(2, 1))
  doAssert m.isSequential
  doAssert m.graph.isNil
  var x = ones([1, 2])
  discard forward(m, x)
  echo "OK sequential path intact"

block residual_add_forward_backward:
  ## y = dense(x) + x ; grads match hand-rolled path.
  setGlobalSeed(31)
  let d = denseLayers.dense(4, 4, "trunk")
  setGlobalSeed(31)
  let dRef = denseLayers.dense(4, 4, "trunk")

  let g = graph("res")
  let xin = g.input("input")
  let h = g.node(d, xin, name = "trunk")
  let y = g.add(h, xin, name = "skip")
  discard g.output(y)
  let m = build(g)

  var x = empty([2, 4])
  fillSin(x, 0.25'f32)
  let gy = ones([2, 4])

  zeroModelGrads(m)
  let yg = forward(m, x)
  let dxg = backward(m, gy)

  zeroLayerGrads(dRef)
  let href = forward(dRef, x)
  var yref = empty(href.shape)
  addInto(yref, href, x)
  closeT(yg, yref)
  # Manual residual backward: dx = dL/dh through dense + gy on skip
  let dh = backward(dRef, gy)
  var dxref = empty(dh.shape)
  addInto(dxref, dh, gy)
  closeT(dxg, dxref, 1e-4'f32)
  closeT(m.grads[0], dRef.grads[0], 1e-4'f32)
  closeT(m.grads[1], dRef.grads[1], 1e-4'f32)
  echo "OK residual add forward/backward"

block mul_and_concat:
  setGlobalSeed(41)
  let d = denseLayers.dense(3, 2, "d")
  let g = graph("mc")
  let xin = g.input("input")
  let a = g.node(d, xin, name = "a")
  # mul by itself (Hadamard) then concat with a along features
  let m1 = g.mul(a, a, name = "sq")
  let cat = g.concat([m1, a], axis = 1, name = "cat")
  discard g.output(cat)
  let m = build(g)
  var x = empty([2, 3])
  fillSin(x, 0.1'f32)
  let y = forward(m, x)
  doAssert y.shape == @[2, 4]
  let gy = ones([2, 4])
  zeroModelGrads(m)
  discard forward(m, x)
  let dx = backward(m, gy)
  doAssert dx.shape == x.shape
  echo "OK mul and concat"

block reject_add_arity:
  let g = graph("badadd")
  let x = g.input("input")
  # concat with one input rejected at builder
  var raised = false
  try:
    discard g.concat([x], axis = 0)
  except ValueError:
    raised = true
  doAssert raised
  echo "OK reject concat arity"

block two_inputs_add:
  setGlobalSeed(51)
  let d = denseLayers.dense(3, 3, "d")
  let g = graph("tin")
  let a = g.input("a")
  let b = g.input("b")
  let za = g.node(d, a, name = "za")
  # second branch identity via add of zeros-path: just add za + projected b
  let zb = g.node(d, b, name = "zb")  # shared dense
  discard g.output(g.add(za, zb, name = "sum"))
  let m = build(g)
  doAssert m.layers.len == 1
  var xa = empty([2, 3]); fillSin(xa, 0.1'f32)
  var xb = empty([2, 3]); fillSin(xb, 0.2'f32)
  var ins = initTable[string, Tensor]()
  ins["a"] = xa
  ins["b"] = xb
  let outs = forward(m, ins)
  doAssert outs.hasKey("output")
  doAssert outs["output"].shape == @[2, 3]
  var gys = initTable[string, Tensor]()
  gys["output"] = ones([2, 3])
  zeroModelGrads(m)
  discard forward(m, ins)
  let gins = backward(m, gys)
  doAssert gins.hasKey("a") and gins.hasKey("b")
  echo "OK two inputs shared dense"

block siamese_shared_finite_diff:
  ## Shared encoder; loss = 0.5 ||za + zb||^2 ; check W grads numerically.
  setGlobalSeed(61)
  let enc = denseLayers.dense(4, 3, "enc")
  let g = graph("siam")
  let a = g.input("a")
  let b = g.input("b")
  let za = g.node(enc, a, name = "enc_a")
  let zb = g.node(enc, b, name = "enc_b")
  discard g.output(g.add(za, zb, name = "sum"))
  let m = build(g)
  bindAutograd(m)

  var xa = empty([2, 4]); fillSin(xa, 0.15'f32)
  var xb = empty([2, 4]); fillSin(xb, 0.22'f32)
  var ins = initTable[string, Tensor]()
  ins["a"] = xa
  ins["b"] = xb

  zeroModelGrads(m)
  let outs = forward(m, ins)
  let s = outs["output"]
  backward(s, s)  # d(0.5||s||^2)/ds = s
  let gW = empty(enc.params[0].grad.shape)
  gW.copyInto(enc.params[0].grad)

  let eps = 1e-3'f32
  proc lossAt(): Scalar =
    # Fresh forward values only (no autograd).
    let ya = forward(enc, xa)
    let yb = forward(enc, xb)
    var acc = 0.0'f32
    for i in 0..<ya.numel:
      let v = ya.basePtr[i] + yb.basePtr[i]
      acc += v * v
    Scalar(0.5'f32 * acc)

  for idx in [0, 2, enc.W.numel - 1]:
    let old = enc.W.basePtr[idx]
    enc.W.basePtr[idx] = old + eps
    let lp = lossAt()
    enc.W.basePtr[idx] = old - eps
    let lm = lossAt()
    enc.W.basePtr[idx] = old
    let num = (lp - lm) / (2.0'f32 * eps)
    close(gW.basePtr[idx], num, 2e-2'f32)
  echo "OK siamese shared finite-diff"

block multi_head_outputs:
  setGlobalSeed(71)
  let trunk = denseLayers.dense(4, 4, "trunk")
  let h1 = denseLayers.dense(4, 2, "h1")
  let h2 = denseLayers.dense(4, 3, "h2")
  let g = graph("heads")
  let x = g.input("input")
  let t = g.node(trunk, x, name = "t")
  discard g.output(g.node(h1, t, name = "o1"), "logits")
  discard g.output(g.node(h2, t, name = "o2"), "aux")
  let m = build(g)
  doAssert m.graph.outputs.len == 2
  var xb = empty([2, 4]); fillSin(xb, 0.1'f32)
  var ins = initTable[string, Tensor]()
  ins["input"] = xb
  let outs = forward(m, ins)
  doAssert outs["logits"].shape == @[2, 2]
  doAssert outs["aux"].shape == @[2, 3]
  var gys = initTable[string, Tensor]()
  gys["logits"] = ones([2, 2])
  gys["aux"] = ones([2, 3])
  zeroModelGrads(m)
  discard forward(m, ins)
  let gins = backward(m, gys)
  doAssert gins["input"].shape == xb.shape
  echo "OK multi-head outputs"

block assign_graph_stable_keys:
  let enc = denseLayers.dense(3, 3, "enc")
  let g = graph("keys")
  let a = g.input("a")
  let b = g.input("b")
  discard g.output(g.add(g.node(enc, a, name = "enc_a"),
                          g.node(enc, b, name = "enc_b")), "output")
  let m = build(g)
  doAssert graphLayerStablePath(m, enc) == "enc"
  assignGraphStableKeys(m)
  doAssert enc.name == "enc"
  # Unnamed layer → nodes.<firstNode>
  let anon = denseLayers.dense(2, 2, "")
  let g2 = graph("anon")
  let x = g2.input("input")
  discard g2.output(g2.node(anon, x, name = "n0"))
  let m2 = build(g2)
  doAssert graphLayerStablePath(m2, anon) == "nodes.n0"
  assignGraphStableKeys(m2)
  doAssert anon.name == "nodes.n0"
  echo "OK assignGraphStableKeys"

echo "ALL test_model_graph passed"
