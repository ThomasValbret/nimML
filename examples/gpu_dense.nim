## nim c -r --path:src --threads:on --mm:atomicArc --passL:-lm examples/gpu_dense.nim
## Requires a real Linux OpenCL GPU driver; no automatic CPU fallback.
import nimml/core/tensor
import nimml/gpu

proc main() =
  let ctx = newOpenClContext(memoryLimit=64*1024*1024)
  defer: close(ctx)
  echo ctx.deviceInfo.name
  let x = toDevice(ctx,ones([2,3]))
  let w1 = toDevice(ctx,full([3,4],0.5'f32))
  let b1 = toDevice(ctx,full([4],0.1'f32))
  let w2 = toDevice(ctx,full([4,1],0.25'f32))
  let b2 = toDevice(ctx,zeros([1]))
  let hidden = dense(x,w1,b1,useRelu=true)
  let prediction = dense(hidden,w2,b2)
  let host = toCpu(prediction)
  echo host[0,0], " ", host[1,0] # approximately 1.6, 1.6
  # Weights and intermediate tensors remained resident until this download.
  # ARC releases buffers and their retained context when this scope ends.
main()
