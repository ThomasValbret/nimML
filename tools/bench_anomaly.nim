import std/[times,monotimes,strutils]
import nimml
let n=1600
let x=empty([n,4]); let q=empty([400,4])
let r=newRng(42)
for i in 0..<x.numel: x.basePtr[i]=r.normal()
for i in 0..<q.numel: q.basePtr[i]=r.normal()
for i in 390..<400:
  for f in 0..<4: q.basePtr[i*4+f]+=9
var isoRef,lofRef:seq[float64]
echo "threads,isolation_fit_ms,isolation_query_ms,lof_fit_ms,lof_query_ms"
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendAuto,deterministic=true)
  withContext(ctx):
    let t0=getMonoTime()
    let iso=fitIsolationForest(x,100,256,51)
    let t1=getMonoTime()
    let iscores=iso.isolationScores(q)
    let t2=getMonoTime()
    let lof=fitLocalOutlierFactor(x,20)
    let t3=getMonoTime()
    let lscores=lof.lofScores(q)
    let t4=getMonoTime()
    if threads==1:
      isoRef=iscores; lofRef=lscores
    else:
      doAssert isoRef==iscores and lofRef==lscores
    echo $threads & "," & $(float64((t1-t0).inNanoseconds)/1e6) & "," &
      $(float64((t2-t1).inNanoseconds)/1e6) & "," &
      $(float64((t3-t2).inNanoseconds)/1e6) & "," &
      $(float64((t4-t3).inNanoseconds)/1e6)
  shutdown(ctx)
