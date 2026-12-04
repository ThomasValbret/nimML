## Pipeline complet : split → standardisation → MLP → fit → éval → confusion.
import std/strformat
import nimml

setGlobalSeed(2025)

const N = 600
var X = empty([N, 3])
var Y = empty([N, 1])
let cx = [0.0, 4.0, -4.0]
let cy = [4.0, -3.0, -3.0]
for i in 0..<N:
  let c = i mod 3
  X.basePtr[i*3 + 0] = Scalar(float64(cx[c]) + 0.7 * float64(globalRng().normal()))
  X.basePtr[i*3 + 1] = Scalar(float64(cy[c]) + 0.7 * float64(globalRng().normal()))
  X.basePtr[i*3 + 2] = Scalar(0.01 * float64(globalRng().normal()))
  Y.basePtr[i] = Scalar(c)

let ds = tensorDataset(X, Y)
let (tr0, te0) = trainTestSplit(ds, 0.2'f32, newRng(42))
let (tr, val0) = trainTestSplit(tr0, 0.2'f32, newRng(43))
echo &"train={tr.len}  val={val0.len}  test={te0.len}"

let zP = fitStandardize(tr)
let trM = mapped(tr, standardizeTransform(zP))
let vaM = mapped(val0, standardizeTransform(zP))
let teM = mapped(te0, standardizeTransform(zP))

let dlTr = dataLoader(trM, 32, shuffle = true, rng = newRng(7))
let dlVa = dataLoader(vaM, 64, shuffle = false)
let dlTe = dataLoader(teM, 64, shuffle = false)

let m = sequential(
  dense(3, 32, "fc1"), activationLayer("relu", "relu1"),
  dense(32, 16, "fc2"), activationLayer("relu", "relu2"),
  dense(16, 3, "logits"))
m.summary()

let opt = adamw(lr = 0.03'f32, wd = 1e-3'f32)
let sch = cosine(opt, 30, 0.0'f32)
let hist = fit(m, dlTr, lossCCE(), opt, epochs = 30,
               valDl = dlVa, sched = sch,
               clipMax = 5.0'f32,
               earlyStopPatience = 8, verbose = true)

echo "\n── Évaluation test ──"
let ev = evaluate(m, dlTe, lossCCE())
echo &"test loss={ev.loss:.4f}  accuracy={ev.acc:.4f}"

let (xb, yb) = makeBatch(dlTe, 0)
let pred = predict(m, xb)
let cm = confusionMatrix(pred, yb, 3)
echo "\nMatrice de confusion (lignes = vrai) :"
printConfusion(cm)
discard hist
