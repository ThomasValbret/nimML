import std/[math, random]
import nimml

randomize(3)

proc numCheck(name: string, f: proc(): float64, x, g: Tensor, tol = 2e-2): bool =
  result = true
  const E = 1e-3
  for i in 0..<x.numel:
    let old = x.basePtr[i]
    x.basePtr[i] = old + Scalar(E)
    let yp = f()
    x.basePtr[i] = old - Scalar(E)
    let ym = f()
    x.basePtr[i] = old
    let num = (yp - ym) / (2.0 * E)
    let ana = float64(g.basePtr[i])
    if abs(num - ana) > tol * max(1.0, max(abs(num), abs(ana))):
      echo "FAIL ", name, " i=", i, " num=", num, " ana=", ana
      return false
  echo "OK ", name

block softmax_props:
  var z = empty([3, 5]); z.randomNormalInPlace(0.0, 1.0)
  let p = softmax(z)
  for i in 0..<3:
    var s: Scalar = 0
    for j in 0..<5: s += p.basePtr[i*5 + j]
    doAssert abs(s - 1.0) < 1e-5
  var z2 = empty([3, 5])
  for i in 0..<z2.numel: z2.basePtr[i] = z.basePtr[i] + 17.0
  let p2 = softmax(z2)
  for i in 0..<p.numel: doAssert abs(p.basePtr[i] - p2.basePtr[i]) < 1e-5
  let ls = logSoftmax(z)
  for i in 0..<ls.numel:
    doAssert abs(ls.basePtr[i] - Scalar(ln(float64(p.basePtr[i])))) < 1e-4

block mse_grad:
  var pred = empty([4, 1]); pred.randomNormalInPlace(0.0, 0.5)
  var y = full([4, 1], 0.3)
  var pp = empty(pred.shape); pp.copyInto(pred); pp.requiresGrad = true
  let L = mseLoss(pp, y)
  backward(L)
  doAssert numCheck("MSE", proc(): float64 =
    var v: float64
    noGrad:
      v = float64(mseLoss(pp, y).basePtr[0])
    v, pp, pp.grad)

block bce_logits_grad:
  var z = empty([6, 1]); z.randomNormalInPlace(0.0, 1.0)
  var y = empty([6, 1])
  for i in 0..<6: y.basePtr[i] = Scalar(i mod 2)
  var zz = empty(z.shape); zz.copyInto(z); zz.requiresGrad = true
  let L = bceLogitsLoss(zz, y)
  backward(L)
  doAssert numCheck("BCE-logits", proc(): float64 =
    var v: float64
    noGrad:
      v = float64(bceLogitsLoss(zz, y).basePtr[0])
    v, zz, zz.grad)

block cce_grad:
  var z = empty([8, 4]); z.randomNormalInPlace(0.0, 1.5)
  let labels = @[0, 3, 2, 1, 1, 0, 3, 2]
  var zz = empty(z.shape); zz.copyInto(z); zz.requiresGrad = true
  let L = cceLoss(zz, labels)
  backward(L)
  doAssert numCheck("CCE", proc(): float64 =
    var v: float64
    noGrad:
      v = float64(cceLoss(zz, labels).basePtr[0])
    v, zz, zz.grad)
  var manual: float64 = 0
  let ls = logSoftmax(z)
  for i in 0..<8: manual -= float64(ls.basePtr[i*4 + labels[i]])
  manual /= 8.0
  doAssert abs(manual - float64(L.basePtr[0])) < 1e-5

block focal_grad:
  var z = empty([6, 3]); z.randomNormalInPlace(0.0, 1.0)
  let labels = @[0, 1, 2, 0, 1, 2]
  var zz = empty(z.shape); zz.copyInto(z); zz.requiresGrad = true
  let L = focalLoss(zz, labels, 2.0'f32)
  backward(L)
  doAssert numCheck("Focal", proc(): float64 =
    var v: float64
    noGrad:
      v = float64(focalLoss(zz, labels, 2.0'f32).basePtr[0])
    v, zz, zz.grad, tol = 5e-2)

block adam_quadratic:
  var x = parameter([1]); x.basePtr[0] = 0.0
  let opt = adam(lr = 0.1'f32)
  for _ in 0..<400:
    x.grad = empty([1])
    x.grad.basePtr[0] = 2.0'f32 * (x.basePtr[0] - 3.0'f32)
    step(opt, @[x], @[x.grad])
  doAssert abs(x.basePtr[0] - 3.0'f32) < 0.01

block adam_vs_sgd:
  proc run(opt: Optimizer, steps: int): float32 =
    randomize(5)
    const N = 64
    var X = empty([N, 2]); X.randomNormalInPlace(0.0, 1.0)
    var Wt = empty([2, 1]); Wt.basePtr[0] = 1.5; Wt.basePtr[1] = -2.0
    let Y = add(mm(X, Wt), full([N, 1], 0.3))
    let l = dense(2, 1)
    var lastLoss: float32 = 0
    for _ in 0..<steps:
      zeroLayerGrads(l)
      let pred = forward(l, X)
      noGrad:
        lastLoss = mseLoss(pred, Y).basePtr[0]
      let g = mseGrad(pred, Y)
      discard backward(l, g)
      step(opt, l.params, l.grads)
    lastLoss

  let la = run(adam(lr = 0.05'f32), 300)
  let ls = run(sgd(lr = 0.001'f32), 300)
  echo "Adam loss=", la, " SGD loss=", ls
  doAssert la < 0.5
  doAssert la < ls

block scheds:
  let opt = adam(lr = 0.1'f32)
  let cos = cosine(opt, 100, 0.0'f32)
  doAssert abs(lrAt(cos, 0) - 0.1) < 1e-6
  doAssert abs(lrAt(cos, 50) - 0.05) < 1e-3
  doAssert abs(lrAt(cos, 100) - 0.0) < 1e-5
  let st = stepLR(opt, 10, 0.5'f32)
  doAssert abs(lrAt(st, 0) - 0.1) < 1e-6
  doAssert abs(lrAt(st, 10) - 0.05) < 1e-6
  doAssert abs(lrAt(st, 20) - 0.025) < 1e-6
  let wc = warmupCosine(opt, 10, 110, 0.0'f32)
  doAssert lrAt(wc, 0) < lrAt(wc, 5)
  doAssert abs(lrAt(wc, 110) - 0.0) < 1e-5

block clipping:
  var p = parameter([100]); p.fill(1.0)
  var g = ones([100]); g.scaleInPlace(g, 10.0)
  let before = gradNorm(@[p], @[g])
  doAssert abs(before - 100.0) < 1e-3
  discard clipGradNorm(@[p], @[g], 5.0'f32)
  doAssert abs(gradNorm(@[p], @[g]) - 5.0) < 1e-3
  clipGradValue(@[g], -0.1'f32, 0.1'f32)
  for i in 0..<g.numel: doAssert abs(g.basePtr[i]) <= 0.1 + 1e-6

block adamw_decay:
  var a = parameter([50]); a.randomNormalInPlace(0.0, 1.0)
  var b = empty(a.shape); b.copyInto(a); b.requiresGrad = true
  let oa = adamw(lr = 0.01'f32, wd = 0.1'f32)
  let ob = adam(lr = 0.01'f32, wd = 0.0'f32)
  for _ in 0..<50:
    var ga = empty(a.shape); ga.fill(0.0)
    step(oa, @[a], @[ga])
    step(ob, @[b], @[ga])
  var na, nb: float64 = 0
  for i in 0..<a.numel:
    na += float64(a.basePtr[i]) * float64(a.basePtr[i])
    nb += float64(b.basePtr[i]) * float64(b.basePtr[i])
  doAssert na < nb

shutdownPool()
echo "T6 OK"
