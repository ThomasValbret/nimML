## Reproducible classic training/inference/codec benchmark. One layout per process.
import std/[monotimes,times,os,strutils]
import nimml

proc digest(blob:string):uint64 =
  result=14695981039346656037'u64
  for c in blob: result=(result xor uint64(ord(c)))*1099511628211'u64
proc digest(t:Tensor):uint64 =
  result=14695981039346656037'u64
  let a=t.contiguous
  for i in 0..<a.numel:
    result=(result xor uint64(cast[uint32](a.basePtr[i])))*1099511628211'u64
proc digest(ids:seq[int]):uint64 =
  result=14695981039346656037'u64
  for i in ids: result=(result xor uint64(i))*1099511628211'u64

let layout=if paramCount()>0: paramStr(1) else: "csr"
let threads=if paramCount()>1: parseInt(paramStr(2)) else: 1
let reps=if paramCount()>2: parseInt(paramStr(3)) else: 5
let workload=if paramCount()>3: parseInt(paramStr(4)) else: 0
doAssert layout in ["dense","csr"] and threads>0 and reps>0 and reps<=100
doAssert workload in [0,1]
let n=if workload==0: 1024 else: 4096
let d=if workload==0: 128 else: 256
let k=8
let rng=newRng(3601'u64)
var coo:seq[CooEntry]
for i in 0..<n:
  if i mod 11!=0:
    for j in 0..<8:
      let col=(i*17+j*31) mod d
      coo.add((i,col,Scalar(int(rng.nextU32() mod 15)+1)/8))
let sparse=csrFromCOO(n,d,coo)
coo= @[]
let x:Tensor=if layout=="dense": sparse.toDense else: nil
let y=empty([n]); let weights=empty([n])
for i in 0..<n:
  y[i]=Scalar((i mod 17)-8)/4
  weights[i]=Scalar(i mod 5)
let centers=zeros([k,d])
for j in 0..<k: centers[j,(j*31) mod d]=1
let ctx=newExecutionContext(threads=threads,backend=backendScalar,deterministic=true)
proc emit(name:string;run:int;t0,t1,t2,t3:MonoTime;state,pred:uint64) =
  if run>=0:
    echo name,",",n,",",d,",",sparse.nnz,",",layout,",",threads,",",run,",",
      float64(inNanoseconds(t1-t0))/1e6,",",float64(inNanoseconds(t2-t1))/1e6,",",
      float64(inNanoseconds(t3-t2))/1e6,",",state,",",pred

echo "case,rows,cols,nnz,layout,threads,rep,fit_ms,predict_ms,codec_ms,state_hash,pred_hash"
withContext(ctx):
  for run in -1..<reps:
    block online:
      var m=newWeightedOnlineRegressor(d,learningRate=0.1,l2=0.01)
      let t0=getMonoTime()
      for step in 0..<3:
        if layout=="dense": m.partialFitOnline(x,y,weights)
        else: m.partialFitOnline(sparse,y,weights)
      let t1=getMonoTime()
      let pred=if layout=="dense": m.onlinePredict(x) else: m.onlinePredict(sparse)
      let t2=getMonoTime()
      let state=encodeClassicModel(m)
      let restored=decodeClassicModel(state,WeightedOnlineLinear)
      doAssert encodeClassicModel(restored)==state
      let t3=getMonoTime()
      emit("weighted_sgd",run,t0,t1,t2,t3,digest(state),digest(pred))
    block cluster:
      var m=newWeightedMiniBatchKMeans(centers)
      let t0=getMonoTime()
      for step in 0..<3:
        if layout=="dense": m.partialFitMiniBatchKMeans(x,weights)
        else: m.partialFitMiniBatchKMeans(sparse,weights)
      let t1=getMonoTime()
      let pred=if layout=="dense": m.predictMiniBatchKMeans(x) else: m.predictMiniBatchKMeans(sparse)
      let t2=getMonoTime()
      let state=encodeClassicModel(m)
      let restored=decodeClassicModel(state,WeightedMiniBatchKMeans)
      doAssert encodeClassicModel(restored)==state
      let t3=getMonoTime()
      emit("weighted_minibatch_kmeans",run,t0,t1,t2,t3,digest(state),digest(pred))
    block pipeline:
      var p=newIncrementalPipeline(newWeightedOnlineRegressor(d),ipMaxAbs)
      let t0=getMonoTime()
      if layout=="dense": p.calibrateIncrementalPipeline(x,weights)
      else: p.calibrateIncrementalPipeline(sparse,weights)
      p.freezeIncrementalPipeline()
      for step in 0..<3:
        if layout=="dense": p.partialFitIncrementalPipeline(x,y,weights)
        else: p.partialFitIncrementalPipeline(sparse,y,weights)
      let t1=getMonoTime()
      let pred=if layout=="dense": p.predict(x) else: p.predict(sparse)
      let t2=getMonoTime()
      let state=encodeClassicModel(p)
      let restored=decodeClassicModel(state,IncrementalPipeline)
      doAssert encodeClassicModel(restored)==state
      let t3=getMonoTime()
      emit("incremental_pipeline",run,t0,t1,t2,t3,digest(state),digest(pred))
shutdown(ctx)
# Linux process peak RSS fallback when GNU time is unavailable.
# No fabricated zero: omit the row when the kernel counter is unavailable.
when defined(linux):
  if paramCount()>4 and fileExists("/proc/self/status"):
    for line in lines("/proc/self/status"):
      if line.startsWith("VmHWM:"):
        let fields=line.splitWhitespace()
        if fields.len==3 and fields[2]=="kB":
          let peak=parseInt(fields[1])
          if peak>0:
            var rss:File
            if open(rss,paramStr(5),fmAppend):
              rss.writeLine(workload,",",layout,",",threads,",",peak)
              rss.close()
        break
