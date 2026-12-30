## Synthetic three-class example. No generalization or GPU speed claim.
import std/[os,tempfiles,json]
import nimml
import nimml/gpu

proc main() =
  let cpuTest = paramCount() == 1 and paramStr(1) == "--cpu-test"
  doAssert paramCount() == 0 or cpuTest
  let ctx = newOpenClContext(deviceKind=(if cpuTest: oclCpuTest else: oclGpu))
  defer: close(ctx)
  let x = empty([9,2])
  let y = empty([9,1])
  for i in 0..<9:
    let label = i div 3
    x[i,0] = (if label == 0: -1'f32 elif label == 1: 1'f32 else: 0'f32) + float32(i mod 3-1)*0.1'f32
    x[i,1] = (if label == 2: 1'f32 else: -1'f32) + float32(i mod 3-1)*0.1'f32
    y[i,0] = float32(label)
  let testX = empty([3,2])
  let testY = empty([3,1])
  for i,v in [-1.1'f32,-0.9,1.2,-1,0.1,1.3]: testX.basePtr[i] = v
  for i in 0..<3: testY[i,0] = float32(i)
  let source = sequential(dense(2,3))
  for p in source.params: p.fill(0)
  let model = toOpenCl(source,ctx,optimizer=openClAdamW(),lossKind=oclSparseCrossEntropy)
  defer: close(model)
  let history = fit(model,x,y,epochs=35,batchSize=4,learningRate=0.05'f32,
                    seed=7'u64,valX=testX,valY=testY)
  let score = evaluate(model,testX,testY,batchSize=2)
  doAssert score.metrics[0][0] == "accuracy" and score.metrics[0][1] > 0.99'f32
  doAssert history.trainLoss[^1] < history.trainLoss[0]*0.1'f32
  let probabilities = predictProbabilities(model,testX)
  for i in 0..<3: doAssert probabilities[i,i] > 0.8'f32
  let dir = createTempDir("nimml-gpu-classifier-","")
  defer: removeDir(dir)
  saveTrainingCheckpoint(model,dir / "training")
  let resumed = loadOpenClTrainingCheckpoint(ctx,dir / "training")
  defer: close(resumed)
  doAssert lossKind(resumed) == oclSparseCrossEntropy
  let resumedScore = evaluate(resumed,testX,testY,batchSize=2)
  doAssert resumedScore == score
  saveModel(model,dir / "inference.safetensors")
  let host = loadModel(dir / "inference.safetensors")
  let hostLogits = predict(host,testX)
  let deviceLogits = predict(model,testX)
  for i in 0..<hostLogits.numel:
    doAssert abs(hostLogits.basePtr[i]-deviceLogits.basePtr[i]) < 1e-4'f32
  let info = ctx.deviceInfo
  let receipt = %*{"schema":"nimml-opencl-classifier-example/v1","passed":true,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"nim_version":NimVersion,
    "commit":getEnv("GITHUB_SHA"),"steps":trainingSteps(model),
    "heldout_accuracy":score.metrics[0][1],"heldout_cross_entropy":score.loss,
    "scope":"synthetic held-out points; not real-data accuracy or benchmark"}
  let output = getEnv("NIMML_OPENCL_CLASSIFIER_EXAMPLE_REPORT")
  if output.len > 0: writeFile(output,$receipt & "\n")
  echo "PASS OpenCL classifier; steps=",trainingSteps(model)," accuracy=",score.metrics[0][1]," is_gpu=",info.isGpu

main()
shutdownPool()
