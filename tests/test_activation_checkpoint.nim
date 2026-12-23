## Segment planner and replay parity, owner gradients, real allocator accounting.
import std/[math,os,strutils]
import nimml

var evidence = "case,value\n"
proc record(name: string; v: int) = evidence.add(name & "," & $v & "\n")
proc close(a,b: float32; tol=2e-5'f32) =
  doAssert abs(a-b) <= tol*max(1.0'f32,abs(b)), $a & " != " & $b
proc closeT(a,b: Tensor; tol=2e-5'f32) =
  doAssert a != nil and b != nil and a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel: close(ac.basePtr[i],bc.basePtr[i],tol)
proc pattern(shape: openArray[int]; scale=0.1'f32): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = scale*float32(sin(float64(i+1)))
proc copyWeights(dst,src: Model) =
  let dp = dst.params
  let sp = src.params
  doAssert dp.len == sp.len
  for i,w in dp: w.copyInto(sp[i])
proc compareGrads(a,b: Model) =
  let ag = a.grads
  let bg = b.grads
  doAssert ag.len == bg.len
  for i,g in ag: closeT(g,bg[i])
proc compareWeights(a,b: Model) =
  let ap = a.params
  let bp = b.params
  for i,p in ap: closeT(p,bp[i])

proc chain(depth,width: int): Model =
  result = sequential("checkpoint-chain")
  for i in 0..<depth:
    result.add(dense(width,width))
    result.add(activationLayer("tanh"))

block planner:
  let m = chain(4,8)
  let p = planActivationMemory(m.layers,[4,8],segmentLayers=2)
  doAssert p.segmentStarts == @[0,2,4,6] and p.outputShape == @[4,8]
  doAssert p.boundaryBytes == 512 and p.replayBytes == 384
  doAssert p.modeledPeakBytes == 896 and p.fullActivationBytes == 1152
  let automatic = planActivationMemory(m.layers,[4,8])
  doAssert automatic.modeledPeakBytes <= p.modeledPeakBytes
  let bounded = planActivationMemory(m.layers,[4,8],maxBoundaryBytes=128)
  doAssert bounded.boundaryBytes == 128 and bounded.segmentStarts == @[0]
  var rejected = false
  try: discard planActivationMemory(m.layers,[4,8],maxBoundaryBytes=127)
  except ValueError: rejected = true
  doAssert rejected
  rejected = false
  try: discard planActivationMemory(m.layers,[high(int),8])
  except ValueError: rejected = true
  doAssert rejected
  let flattened = sequential(flatten(),dense(6,2),activationLayer("relu"))
  let flatPlan = planActivationMemory(flattened.layers,[4,2,3])
  doAssert flatPlan.outputShape == @[4,2]
  record("planner_explicit_boundary_bytes",p.boundaryBytes)
  record("planner_auto_peak_payload",automatic.modeledPeakBytes)

proc tiedModel(): Model =
  let a = dense(4,4,"a")
  let b = denseMixed(4,4,dpBFloat16,"b")
  tieDenseWeight(b,a)
  setParameterTrainable(b.pB,false)
  sequential(a,activationLayer("gelu"),b,activationLayer("tanh"),dense(4,2))

block parity:
  for mode in [dmManual,dmAutograd]:
    let full = tiedModel()
    let replay = tiedModel()
    copyWeights(replay,full)
    enableActivationCheckpointing(replay,segmentLayers=2)
    let x = pattern([3,4])
    let xx = pattern([3,4])
    let gy = pattern([3,2],0.5)
    var dx0,dx1: Tensor
    if mode == dmAutograd:
      bindAutograd(full)
      bindAutograd(replay)
      x.requiresGrad = true
      xx.requiresGrad = true
      let y0 = forward(full,x)
      let y1 = forward(replay,xx)
      closeT(y0,y1)
      backward(y0,gy)
      backward(y1,gy)
      dx0 = x.grad
      dx1 = xx.grad
    else:
      let y0 = forward(full,x)
      let y1 = forward(replay,xx)
      closeT(y0,y1)
      doAssert replay.retainedCheckpointBytes == replay.activationMemoryPlan([3,4]).boundaryBytes
      dx0 = backward(full,gy)
      dx1 = backward(replay,gy)
      doAssert replay.retainedCheckpointBytes == 0
    closeT(dx0,dx1)
    compareGrads(full,replay)
    doAssert DenseLayer(replay.layers[0]).W == DenseLayer(replay.layers[2]).W
    doAssert DenseLayer(replay.layers[2]).grads[1][0] == 0
  record("manual_autograd_tied_mixed_parity",2)

block train_accumulation:
  for mode in [dmManual,dmAutograd]:
    let full = tiedModel()
    let replay = tiedModel()
    copyWeights(replay,full)
    enableActivationCheckpointing(replay)
    let opt0 = adam(lr=0.01'f32)
    let opt1 = adam(lr=0.01'f32)
    configure(full,opt0,lossMSE(),diffMode=mode,prepareOptimizations=true,accumSteps=2)
    configure(replay,opt1,lossMSE(),diffMode=mode,prepareOptimizations=true,accumSteps=2)
    for i in 0..1:
      # Different batch shapes force a fresh plan, including a short final batch.
      let xb = pattern([3-i,4])
      let yb = pattern([3-i,2],0.7)
      let v0 = trainStep(full,xb,yb,lossMSE(),opt0,mode,0,accumIndex=i,doStep=i==1)
      let v1 = trainStep(replay,xb,yb,lossMSE(),opt1,mode,0,accumIndex=i,doStep=i==1)
      close(v0,v1)
    compareWeights(full,replay)
    doAssert opt0.t == 1 and opt1.t == 1
  record("accumulated_optimizer_parity",2)

block deferred_autograd:
  let l = dense(1,1)
  l.W[0,0] = 2
  let m = sequential(l)
  enableActivationCheckpointing(m,1)
  bindAutograd(m)
  let x1 = full([1,1],3)
  let x2 = full([1,1],5)
  x1.requiresGrad = true
  x2.requiresGrad = true
  let y1 = forward(m,x1)
  let y2 = forward(m,x2)
  backward(add(y1,y2),ones([1,1]))
  close(l.grads[0][0,0],8)
  close(l.grads[1][0],2)
  close(x1.grad[0,0],2)
  close(x2.grad[0,0],2)
  var rejected = false
  try: backward(y1,ones([1,1]))
  except ValueError: rejected = true
  doAssert rejected
  close(l.grads[0][0,0],8)
  record("independent_deferred_autograd_runs",2)

block validation:
  let l = dense(1,1)
  l.W[0,0] = 2
  let m = sequential(l)
  enableActivationCheckpointing(m,1)
  let x = full([1,1],3)
  let y = forward(m,x)
  doAssert y[0,0] == 6
  x[0,0] = 99
  close(backward(m,ones([1,1]))[0,0],2)
  close(l.grads[0][0,0],3)
  zeroModelGrads(m)
  discard forward(m,x)
  l.W[0,0] = 7 # public direct write, version counter not touched
  var rejected = false
  try: discard backward(m,ones([1,1]))
  except ValueError: rejected = true
  doAssert rejected and l.grads[0][0,0] == 0 and m.retainedCheckpointBytes == 0
  discard forward(m,x)
  rejected = false
  try: discard forward(m,ones([1,2]))
  except ValueError: rejected = true
  doAssert rejected
  rejected = false
  try: discard backward(m,ones([1,1]))
  except ValueError: rejected = true
  doAssert rejected and l.grads[0][0,0] == 0
  disableActivationCheckpointing(m)
  doAssert not m.activationCheckpointingEnabled
  let unsafeModel = sequential(dense(1,1),dropoutLayer(0.5))
  rejected = false
  try: enableActivationCheckpointing(unsafeModel)
  except ValueError: rejected = true
  doAssert rejected and not unsafeModel.activationCheckpointingEnabled
  record("mutation_stale_unsafe_rejections",3)

block memory_account:
  let baseline = chain(6,64)
  let replay = chain(6,64)
  copyWeights(replay,baseline)
  enableActivationCheckpointing(replay,segmentLayers=4)
  let x = pattern([64,64])
  let gy = pattern([64,64],0.2)
  proc measure(m: Model): tuple[retained,forwardPeak,totalPeak: int] =
    let ctx = newExecutionContext(threads=1,backend=backendScalar,
                                  deterministic=true,memoryLimit=64*1024*1024)
    try:
      withContext(ctx):
        let y = forward(m,x)
        result.retained = ctx.memoryUsed
        result.forwardPeak = ctx.memoryPeakUsed
        doAssert y.shape == gy.shape
        let dx = backward(m,gy)
        doAssert dx.shape == x.shape
        result.totalPeak = ctx.memoryPeakUsed
        doAssert result.forwardPeak >= result.retained and result.totalPeak >= result.forwardPeak
    finally:
      shutdown(ctx)
  let a = measure(baseline)
  let b = measure(replay)
  doAssert b.retained < a.retained
  record("full_retained_allocator_bytes",a.retained)
  record("checkpoint_retained_allocator_bytes",b.retained)
  record("full_forward_peak_allocator_bytes",a.forwardPeak)
  record("checkpoint_forward_peak_allocator_bytes",b.forwardPeak)
  record("full_step_peak_allocator_bytes",a.totalPeak)
  record("checkpoint_step_peak_allocator_bytes",b.totalPeak)

let proofDir = getEnv("OMNITEST_PROOF_DIR")
if proofDir.len > 0 and getEnv("OMNITEST_PROOF_DEPTH") in ["2","3"]:
  writeFile(proofDir / "2" / "activation-checkpoint-observations.csv",evidence)
echo evidence
echo "test_activation_checkpoint: OK"
