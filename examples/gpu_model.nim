## Optional high-level OpenCL Model adapter. Default REQUIRES a physical GPU.
## Explicit --cpu-test selects CPU OpenCL for qualification, not performance.
import std/[os,tempfiles]
import nimml
import nimml/gpu

proc main() =
  let kind = if paramCount()==1 and paramStr(1)=="--cpu-test": oclCpuTest else: oclGpu
  let ctx = newOpenClContext(deviceKind=kind)
  defer: close(ctx)
  let cpu = sequential(dense(1,1))
  for p in cpu.params: p.fill(0)
  let model = toOpenCl(cpu,ctx)
  defer: close(model)
  let x = empty([9,1])
  let y = empty([9,1])
  for i in 0..<9:
    x[i,0] = float32(i-4)/4'f32
    y[i,0] = 2*x[i,0]+1
  let history = fit(model,x,y,epochs=30,batchSize=4,
                    learningRate=0.15'f32,shuffle=true,seed=7'u64)
  let score = evaluate(model,x,y)
  doAssert history.trainLoss.len==30 and trainingSteps(model)==90
  doAssert score.loss<1e-4
  let dir = createTempDir("nimml-gpu-model-example-","")
  defer: removeDir(dir)
  let path = dir / "model.safetensors"
  saveModel(model,path)
  let restored = loadModel(path) # existing ordinary CPU API
  let prediction = predict(restored,x)
  doAssert meanSquaredError(prediction,y)<1e-4
  echo "PASS model bridge; device=",ctx.deviceInfo.name,
       " is_gpu=",ctx.deviceInfo.isGpu," MSE=",score.loss
main()
shutdownPool()
