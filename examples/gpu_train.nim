## Resident FP32 training; default requires a real OpenCL GPU.
## --cpu-test explicitly selects a CPU OpenCL implementation such as PoCL.
import std/os
import nimml/core/tensor
import nimml/gpu

proc main() =
  var deviceKind=oclGpu
  if paramCount()>0:
    if paramCount()!=1 or paramStr(1)!="--cpu-test":
      raise newException(ValueError,"usage: gpu_train [--cpu-test]")
    deviceKind=oclCpuTest
  let ctx=newOpenClContext(deviceKind=deviceKind,memoryLimit=64*1024*1024)
  defer: close(ctx)
  let hostX=empty([5,1])
  let hostY=empty([5,1])
  for i in 0..<5:
    hostX[i,0]=float32(i-2)*0.5'f32
    hostY[i,0]=2*hostX[i,0]+1
  let x=toDevice(ctx,hostX)
  defer: close(x)
  let y=toDevice(ctx,hostY)
  defer: close(y)
  # One linear layer. Add weight/bias pairs for a hidden-ReLU MLP.
  let model=newOpenClMlp(ctx,[zeros([1,1])],[zeros([1])])
  defer: close(model)
  var loss=0'f32
  for step in 0..<60:
    loss=trainStep(model,x,y,learningRate=0.1'f32)
  let prediction=predict(model,x)
  defer: close(prediction)
  let actual=toCpu(prediction)
  for i in 0..<5: doAssert abs(actual[i,0]-hostY[i,0])<0.01'f32
  doAssert model.trainingSteps==60 and loss<0.001'f32
  echo "device=",ctx.deviceInfo.name," isGpu=",ctx.deviceInfo.isGpu
  echo "steps=",model.trainingSteps," final pre-update mean MSE=",loss
  echo "Resident OpenCL training example: OK"

main()
