## Standalone consumer example: no imports from the NimML source tree.
import std/[os, tempfiles]
import nimml

setGlobalSeed(7)
let x = zeros([5,1])
let y = zeros([5,1])
for i in 0..<5:
  x[i,0] = Scalar(i-2) * 0.5'f32
  y[i,0] = 2*x[i,0]+1

let testX = zeros([3,1])
testX[0,0] = -0.75'f32
testX[1,0] = 0.25'f32
testX[2,0] = 0.75'f32
let testY = zeros([3,1])
for i in 0..<3: testY[i,0] = 2*testX[i,0]+1

let model = sequential(dense(1,1))
configure(model, sgd(lr = 0.1'f32), lossMSE(), [Metric(metricRMSE())])
discard fit(model, x, y, epochs = 60, batchSize = 2,
            valX = testX, valY = testY, seed = 7'u64, verbose = false)
let score = evaluate(model, testX, testY)
doAssert score.loss < 1e-4
echo "Held-out MSE: ", score.loss

let dir = createTempDir("nimml-quickstart-", "")
try:
  let path = dir / "model.safetensors"
  saveModel(model, path)
  let restored = loadModel(path)
  let pred = predict(restored, testX)
  doAssert pred.shape == testY.shape
  doAssert meanSquaredError(pred, testY) < 1e-4
  let restoredScore = evaluate(restored, testX, testY, lossMSE())
  doAssert abs(restoredScore.loss-score.loss) < 1e-6
  echo "Installed NimML consumer: OK"
finally:
  removeDir(dir)
shutdownPool()
