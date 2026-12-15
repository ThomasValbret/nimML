## Run this exact workload on both revisions on a quiet fixed CPU allocation.
## Medians are wall times, lower is better; no timing thresholds in CI.
import std/[monotimes,times,algorithm,os,strutils]
import nimml
import nimml/nn/moe
import nimml/nn/architectures/ssm

proc medianMs(fn:proc()):float64 =
  for _ in 0..<3: fn()
  var readings:seq[float64]
  for _ in 0..<9:
    let start=getMonoTime()
    fn()
    readings.add(float64(inNanoseconds(getMonoTime()-start))/1e6)
  readings.sort()
  readings[readings.len div 2]

proc measure(name:string,n:int,fn:proc()) =
  echo name,",",n,",",medianMs(fn)

let threads=if paramCount()>0: @[parseInt(paramStr(1))] else: @[1,2,4,8]
setGlobalSeed(42)
echo "case,threads,median_ms"
for n in threads:
  let ctx=newExecutionContext(threads=n,seed=42,deterministic=true)
  withContext(ctx):
    for (m,k,p) in [(1,2048,2048),(32,512,1024),(257,512,769),(512,512,512)]:
      let a=full([m,k],0.01); let b=full([k,p],0.02); let c=zeros([m,p])
      measure("gemm_" & $m & "x" & $k & "x" & $p,n,proc()=matmul(c,a,b))
    let a=full([1,4099,3,32],0.9); let bu=full(a.shape,0.01)
    let c=full([1,4099,32],0.02); let y=zeros([1,4099,3]); let h=zeros(a.shape)
    measure("ssm_long_thin",n,proc()=ssmScanParallel(y,a,bu,c,nil,nil,nil,h))
    let cfg=moeConfig(64,128,4,topK=4,ffn=ffGelu)
    let moe=moeFfn(cfg); moe.training=false
    let x=full([2,64,64],0.03)
    measure("moe_four_experts",n,proc()=discard forward(moe,x))
    let b=graph(); let z=b.input()
    let l1=seqLinear(256,256); let l2=seqLinear(256,256)
    l1.training=false; l2.training=false
    let left=b.node(l1,z); let right=b.node(l2,z)
    discard b.output(b.add(left,right))
    let g=b.compile(); let inp=full([128,256],0.04)
    measure("graph_2_branch",n,proc()=discard forward(g,inp,false))
  shutdown(ctx)
shutdownPool()
