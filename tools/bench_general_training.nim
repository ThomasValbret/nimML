## Generic CPU ML benchmark. Copy unchanged to the baseline revision.
import std/[algorithm, monotimes, times, os, strutils]
import nimml

let reps = if paramCount() > 0: parseInt(paramStr(1)) else: 7
let threads = if paramCount() > 1: parseInt(paramStr(2)) else: 4
let ctx = newExecutionContext(threads=threads, backend=backendAuto)
doAssert reps > 0 and threads > 0

proc digest(t: Tensor): uint64 =
  result = 14695981039346656037'u64
  for i in 0..<t.numel:
    result = (result xor uint64(cast[uint32](t.basePtr[i]))) * 1099511628211'u64

proc bench(name: string; run: proc(): uint64; prepare: proc() = nil) =
  var samples: seq[float64]
  var hash: uint64
  var allocs = 0
  for i in -2..<reps:
    if prepare != nil: prepare()
    resetBufferAllocCount()
    let start = getMonoTime()
    hash = run()
    let elapsed = float64(inNanoseconds(getMonoTime()-start))/1e6
    if i >= 0:
      samples.add(elapsed)
      allocs += bufferAllocCount()
  let raw = samples.join(";")
  samples.sort()
  echo name, ",", threads, ",", samples[samples.len div 2], ",", allocs, ",", hash, ",", raw

proc random(shape: openArray[int]): Tensor =
  result = empty(shape)
  result.randomUniformInPlace(-0.5, 0.5)

echo "case,threads,median_ms,allocs,checksum,samples_ms"
withContext(ctx):
  setGlobalSeed(20261219)
  for (n,d,k) in [(256,8,4),(4096,32,16),(4096,64,32)]:
    let x = random([n,d])
    bench("kmeans_" & $n & "_" & $d & "_" & $k, proc(): uint64 =
      let m = fitKMeans(x,k,5,newRng(42))
      digest(m.centers) xor uint64(cast[uint32](m.inertia)) xor uint64(m.nIter))
  for (nt,nq,d,k) in [(64,8,8,3),(8192,128,32,3),(8192,128,32,16),(1024,64,32,512)]:
    let x = random([nt,d]); let q = random([nq,d]); let y = random([nt,1])
    let m = fitKNN(x,y,k)
    bench("knn_" & $nt & "_" & $nq & "_" & $k, proc(): uint64 =
      digest(knnPredict(m,q,false)))
  for (n,c,h,w) in [(1,3,8,8),(1,32,48,48),(8,16,28,28)]:
    let x = random([n,c,h,w])
    let cols = im2col(x,3,3,1,1,1,1,h,w)
    let gy = random([n,32,h,w])
    let prefix = $n & "_" & $c & "_" & $h
    bench("im2col_" & prefix, proc(): uint64 = digest(im2col(x,3,3,1,1,1,1,h,w)))
    bench("col2im_" & prefix, proc(): uint64 = digest(col2im(cols,n,c,h,w,3,3,1,1,1,1,h,w)))
    let m = sequential(conv2d(c,32,3,3,pH=1,pW=1,kernel=ckIm2col))
    let opt = adam()
    let loss = lossMSE()
    configure(m,opt,loss,prepareOptimizations=true)
    bench("cnn_train_" & prefix, proc(): uint64 =
      uint64(cast[uint32](trainStep(m,x,gy,loss,opt,dmManual,0.0'f32))))
  for n in [8192,262144,2097152]:
    for kind in ["adam","rmsprop","momentum"]:
      let p = random([n]); let g = random([n])
      let opt = case kind
        of "adam": adam(wd=0.01)
        of "rmsprop": rmsprop()
        else: sgd(momentum=0.9)
      opt.warmState([p])
      bench(kind & "_clip_zero_" & $n, proc(): uint64 =
        opt.fusedStep([p],[g],clipMax=1,zeroAfter=true)
        uint64(cast[uint32](p.basePtr[n div 2])), proc() = g.fill(0.125))
  for (batch,d,h) in [(16,32,64),(64,512,1024)]:
    let x = random([batch,d]); let y = random([batch,32])
    let m = mlp([d,h,h,32],daRelu,daNone)
    let opt = adam()
    let loss = lossMSE()
    configure(m,opt,loss,prepareOptimizations=true)
    bench("mlp_train_" & $batch & "_" & $d, proc(): uint64 =
      uint64(cast[uint32](trainStep(m,x,y,loss,opt,dmManual,0.0'f32))))
shutdown(ctx)
