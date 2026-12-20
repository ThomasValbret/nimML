import std/[times,monotimes,strutils]
import nimml

let n=1600
let x=empty([n,3])
var truth=newSeq[int](n)
for i in 0..<n:
  truth[i]=i div 400
  for f in 0..<3:
    x.basePtr[i*3+f]=float32(truth[i]*10)+float32((i*(f*6+7)) mod 97)/100
var expected:seq[int]
var expectedScore:float64
echo "threads,dbscan_ms,silhouette_ms,ari,silhouette"
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,backend=backendAuto,deterministic=true)
  withContext(ctx):
    let t0=getMonoTime()
    let db=fitDBSCAN(x,0.3,4)
    let t1=getMonoTime()
    let score=silhouetteScore(x,db.labels)
    let t2=getMonoTime()
    let ari=adjustedRandIndex(truth,db.labels)
    doAssert ari==1
    if threads==1:
      expected=db.labels
      expectedScore=score
    else:
      doAssert db.labels==expected and score==expectedScore
    echo $threads & "," & $(float64((t1-t0).inNanoseconds)/1e6) & "," &
      $(float64((t2-t1).inNanoseconds)/1e6) & "," & $ari & "," & score.formatFloat(ffDecimal,8)
  shutdown(ctx)
