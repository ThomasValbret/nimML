## Audit regression suite: scalar and SIMD; no timing-based success criteria.
import std/[math,atomics,cpuinfo,strutils]
import nimml
import nimml/nn/layers/initialization
import nimml/nn/layers/linear as denseLayers
import nimml/nn/architectures/transformer/blocks as transformerBlocks

proc close(a,b: Scalar,tol = 1e-5'f32) =
  doAssert abs(a-b) <= tol, $a & " != " & $b

block strideOverflow:
  var rejected = false
  try: discard zeros([0,high(int),2])
  except ValueError: rejected = true
  doAssert rejected
  let z = zeros([0,3,4])
  doAssert z.numel == 0 and z.isContiguous
  let x = ones([1,3]).broadcastTo([2,3])
  rejected = false
  try: x.fill(2)
  except ValueError: rejected = true
  doAssert rejected

block sameGraph:
  let x = full([2],2)
  x.requiresGrad = true
  let y = sumT(mul(x,x))
  backward(y)
  close(x.grad.basePtr[0],4)
  backward(y)
  close(x.grad.basePtr[0],8)
  zeroGrad(x)
  backward(y)
  close(x.grad.basePtr[0],4)

block leafBackward:
  let x = parameter([2])
  backward(x,full([2],2))
  backward(x,full([2],3))
  close(x.grad.basePtr[0],5)

block gradientShape:
  let x = parameter([2,2])
  var rejected = false
  try: addGrad(x,ones([4]))
  except ValueError: rejected = true
  doAssert rejected

block adamDecay:
  # Nine elements exercise vector lanes and tail. With zero gradient,
  # coupled Adam must still change moments; AdamW must leave moments zero.
  let p = full([9],2)
  let g = zeros([9])
  let a = adam(lr=0.1'f32,wd=0.25'f32)
  a.step([p],[g])
  for i in 0..<9:
    close(p.basePtr[i],1.9)
    close(g.basePtr[i],0)
  let w = full([9],2)
  let aw = adamw(lr=0.1'f32,wd=0.25'f32)
  aw.step([w],[g])
  for i in 0..<9: close(w.basePtr[i],1.95)
  let sg = full([9],2)
  sgd(lr=0.1'f32,wd=0.25'f32).step([sg],[ones([9])])
  for i in 0..<9: close(sg.basePtr[i],1.85)

block initAndDropout:
  doAssert parameterFans([64,32,3,3]) == (288,576)
  doAssert parameterFans([32,64]) == (32,64)
  setGlobalSeed(41)
  let c = conv2d(8,16,3,3)
  setGlobalSeed(41)
  let r = globalRng()
  let sd = sqrt(2.0/72.0)
  for i in 0..<c.W.numel: close(c.W.basePtr[i],Scalar(sd)*r.normal())
  let d = dropoutLayer(0.5'f32)
  let x = ones([128])
  setGlobalSeed(7)
  let a = forward(d,x)
  setGlobalSeed(7)
  let b = forward(d,x)
  for i in 0..<x.numel: close(a.basePtr[i],b.basePtr[i])
  var rejected = false
  try: discard dropoutLayer(1.0'f32)
  except ValueError: rejected = true
  doAssert rejected
  let d0 = denseLayers.dense(2,3)
  doAssert forward(d0,ones([1,2])).shape == @[1,3]
  let t = transformerBlocks.transformerBlock(transformerBlocks.transformerConfig(4,2,8))
  doAssert forward(t,ones([1,2,4])).shape == @[1,2,4]

var visits: array[257,Atomic[int]]
var completed: Atomic[int]
proc countRange(a,b:int) {.gcsafe.} =
  for i in a..<b: discard visits[i].fetchAdd(1)

proc client(id:int) {.thread.} =
  for i in 0..<8:
    if id == 2:
      shutdownPool()
    else:
      parallelForChunks(257,countRange)
      discard completed.fetchAdd(1)

block poolLifecycle:
  for i in 0..<3:
    parallelForChunks(257,countRange)
    shutdownPool()
  for i in 0..<257: doAssert visits[i].load() == 3
  var threads: array[3,Thread[int]]
  for i in 0..<3: createThread(threads[i],client,i)
  for i in 0..<3: joinThread(threads[i])
  doAssert completed.load() == 16
  for i in 0..<257: doAssert visits[i].load() == 19
  var rejected = false
  try:
    parallelForChunks(257,proc(a,b:int) {.gcsafe.} =
      if a == 0: raise newException(ValueError,"master error"))
  except ValueError: rejected = true
  doAssert rejected
  if countProcessors() > 1:
    rejected = false
    var gotMsg = ""
    try:
      parallelForChunks(257,proc(a,b:int) {.gcsafe.} =
        if a > 0: raise newException(ValueError,"worker error detail"))
    except WorkerJobError as e:
      rejected = true
      gotMsg = e.msg
    doAssert rejected
    doAssert gotMsg.contains("worker error detail"), gotMsg
  # The same pool remains usable after both failure paths.
  parallelForChunks(257,proc(a,b:int) {.gcsafe.} =
    parallelForChunks(b-a,proc(x,y:int) {.gcsafe.} =
      for i in x..<y: discard visits[a+i].fetchAdd(1)))
  for i in 0..<257: doAssert visits[i].load() == 20
  shutdownPool()

block independentPools:
  ## N2: two pools can run overlapping parallel work without sharing submitLock.
  var aHits: array[128, Atomic[int]]
  var bHits: array[128, Atomic[int]]
  var aDone, bDone: Atomic[int]
  let poolA = newThreadPool()
  let poolB = newThreadPool()
  type PoolJob = object
    pool: pointer
    hits: ptr array[128, Atomic[int]]
    done: ptr Atomic[int]
  proc runPool(job: PoolJob) {.thread.} =
    let p = cast[ThreadPool](job.pool)
    for _ in 0..<4:
      parallelForChunks(p, 128, proc(t0, t1: int) {.gcsafe.} =
        for i in t0..<t1: discard job.hits[i].fetchAdd(1))
    discard job.done[].fetchAdd(1)
  var ta, tb: Thread[PoolJob]
  createThread(ta, runPool, PoolJob(pool: cast[pointer](poolA), hits: addr aHits, done: addr aDone))
  createThread(tb, runPool, PoolJob(pool: cast[pointer](poolB), hits: addr bHits, done: addr bDone))
  joinThread(ta)
  joinThread(tb)
  doAssert aDone.load() == 1 and bDone.load() == 1
  for i in 0..<128:
    doAssert aHits[i].load() == 4
    doAssert bHits[i].load() == 4
  shutdown(poolA)
  shutdown(poolB)

echo "audit regressions OK"
