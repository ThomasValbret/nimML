## Copy unchanged to base and candidate; fixed seeds and budgets, raw samples.
import std/[algorithm, monotimes, times, os, strutils]
import nimml
let reps = if paramCount()>0: parseInt(paramStr(1)) else: 5
let threads = if paramCount()>1: parseInt(paramStr(2)) else: 4
let ctx = newExecutionContext(threads=threads,backend=backendAuto)
proc digest(t: Tensor): uint64 =
  result = 14695981039346656037'u64
  for i in 0..<t.numel:
    result = (result xor uint64(cast[uint32](t.basePtr[i]))) * 1099511628211'u64
proc bench(name: string; run: proc(): uint64) =
  var samples: seq[float64]
  var hash: uint64
  for i in -1..<reps:
    let start = getMonoTime()
    hash = run()
    if i>=0: samples.add(float64(inNanoseconds(getMonoTime()-start))/1e6)
  let raw = samples.join(";")
  samples.sort()
  echo name,",",threads,",",samples[samples.len div 2],",",hash,",",raw
proc values(shape: openArray[int]; seed: uint64): Tensor =
  result = empty(shape)
  let r = newRng(seed)
  for i in 0..<result.numel: result.basePtr[i] = r.nextF32()-0.5'f32

echo "case,threads,median_ms,checksum,samples_ms"
withContext(ctx):
  for (n,d,nt) in [(128,6,6),(2048,24,16),(4096,48,20)]:
    let x = values([n,d],42)
    let yc = empty([n,1]); let yr = empty([n,1])
    for i in 0..<n:
      let v = x.basePtr[i*d]*0.7'f32+x.basePtr[i*d+1]*0.3'f32
      yc.basePtr[i] = if v>0: 1'f32 else: 0'f32
      yr.basePtr[i] = v
    for kind in [tkClassify,tkRegress]:
      let y = if kind==tkClassify: yc else: yr
      bench("tree_" & $n & "_" & $d & "_" & $kind,proc():uint64 =
        digest(predictTree(fitDecisionTree(x,y,kind,6,rng=newRng(7)),x)))
      bench("forest_" & $n & "_" & $d & "_" & $kind,proc():uint64 =
        digest(predictForest(fitRandomForest(x,y,kind,nt,6,rng=newRng(7)),x)))
      let forest = fitRandomForest(x,y,kind,nt,6,rng=newRng(7))
      bench("forest_predict_" & $n & "_" & $d & "_" & $kind,proc():uint64 =
        digest(predictForest(forest,x)))
  for (n,d) in [(128,8),(2048,32),(4096,64)]:
    let x = values([n,d],42)
    let y = empty([n,1])
    let yc = empty([n,1])
    for i in 0..<n:
      y.basePtr[i] = 0.1'f32+0.7'f32*x.basePtr[i*d]-0.3'f32*x.basePtr[i*d+1]
      yc.basePtr[i] = if y.basePtr[i]>0: 1'f32 else: 0'f32
    bench("linreg_" & $n & "_" & $d,proc():uint64 =
      digest(fitLinearRegression(x,y,0.01'f32).w))
    bench("logreg_" & $n & "_" & $d,proc():uint64 =
      digest(fitLogisticRegression(x,yc,20).w))
    bench("pca_" & $n & "_" & $d,proc():uint64 =
      digest(fitPCA(x,min(8,d)).components))
  let wide=values([32,128],42)
  bench("pca_32_128",proc():uint64 = digest(fitPCA(wide,8).components))
shutdown(ctx)
