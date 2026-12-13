## Exemple court: API haut niveau (configure/fit) + accès granulaire aux params.
import nimml

setGlobalSeed(1)
const N = 200
var X = empty([N, 2])
var Y = empty([N, 1])
for i in 0..<N:
  let c = i mod 2
  let sgn = if c == 0: 1.0 else: -1.0
  X.basePtr[i*2] = Scalar(sgn + 0.3 * float64(globalRng().normal()))
  X.basePtr[i*2+1] = Scalar(sgn + 0.3 * float64(globalRng().normal()))
  Y.basePtr[i] = Scalar(c)

let ds = tensorDataset(X, Y)
let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(1))
let dlTr = dataLoader(tr, 32, true, rng = newRng(1))
let dlTe = dataLoader(te, 32, false)

let model = sequential(
  dense(2, 16, "fc1"),
  activationLayer("relu"),
  dense(16, 1, "out"),
  activationLayer("sigmoid"),
)
configure(model, adam(lr = 0.05'f32), lossBCE(),
          metrics = [Metric(metricAccuracy())],
          prepareOptimizations = true)

echo "params = ", model.numParams, "  configured = ", isConfigured(model)
let hist = fit(model, dlTr, epochs = 15, valDl = dlTe, verbose = true,
               earlyStopPatience = 5)
echo "final val_acc = ", hist.valAcc[^1]

# Granular: inspect first layer weights without leaving the same model object.
let w0 = model.layers[0].params[0]
echo "fc1 W[0,0] = ", w0.basePtr[0]
