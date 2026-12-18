## Same benchmark source can run on the preceding revision. Timings exclude
## graph construction and zeroing leaves, measure backward wall-clock only.
import std/[monotimes,times,algorithm,os,strutils]
import nimml

proc medianBackward(loss:Tensor; leaves:seq[Tensor]):float64 =
  for _ in 0..<3:
    zeroGrad(leaves); backward(loss)
  var readings:seq[float64]
  for _ in 0..<9:
    zeroGrad(leaves)
    let t=getMonoTime()
    backward(loss)
    readings.add(float64(inNanoseconds(getMonoTime()-t))/1e6)
  readings.sort()
  readings[readings.len div 2]

proc report(name:string,n:int,loss:Tensor,leaves:seq[Tensor]) =
  echo name,",",n,",",medianBackward(loss,leaves)

let threads=if paramCount()>0: @[parseInt(paramStr(1))] else: @[1,2,4,8]
echo "case,threads,median_ms"
for n in threads:
  let ctx=newExecutionContext(threads=n,seed=42,deterministic=true)
  withContext(ctx):
    for (count,rows,width) in [(2,64,256),(4,64,256),(8,64,256),(4,256,512),(1,256,512)]:
      let x=full([rows,width],0.01); x.requiresGrad=true
      var leaves = @[x]
      var terms:seq[Tensor]
      for _ in 0..<count:
        let w=full([width,width],0.02); w.requiresGrad=true
        leaves.add(w)
        terms.add(mm(x,w))
      var loss=terms[0]
      for i in 1..<terms.len: loss=loss+terms[i]
      report("mm_" & $count & "x" & $rows & "x" & $width,n,meanT(loss),leaves)
    # Independent expensive rules with serial loops (not GEMM), including
    # broadcasting reductions. Measure scheduler benefit apart from GEMM.
    let x = full([65537],0.3); x.requiresGrad=true
    let a=tanh(x); let b=sigmoid(x); let c=exp(x); let d=x*x
    report("elementwise_4",n,meanT((a+b)+(c+d)),@[x])
  shutdown(ctx)
shutdownPool()
