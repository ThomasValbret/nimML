## Synthetic held-out calibration and paired ranking benchmark.
## Build: nim c -d:release --path:src --threads:on --mm:atomicArc
##        --passC:-O3 --passL:-lm -o:build/bench_model_evaluation tools/bench_model_evaluation.nim
## Run: build/bench_model_evaluation 1 5
import std/[math,monotimes,times,os,strutils]
import nimml
let threads=if paramCount()>0: parseInt(paramStr(1)) else: 1
let reps=if paramCount()>1: parseInt(paramStr(2)) else: 5
let ctx=newExecutionContext(threads=threads,deterministic=true)
proc ms(t:MonoTime):float64 = float64(inNanoseconds(getMonoTime()-t))/1e6
proc sigmoid(z:float64):float64 = 1/(1+exp(-z))
proc brier(p,y:Tensor):float64 =
  for i in 0..<p.numel:
    let d=float64(p.basePtr[i])-float64(y.basePtr[i])
    result+=d*d/float64(p.numel)
proc generate(n:int;seed:uint64):tuple[scores,truth,raw:Tensor] =
  let r=newRng(seed)
  result=(empty([n,1]),empty([n,1]),empty([n,1]))
  for i in 0..<n:
    let z=float64(int(r.nextBounded(201))-100)/40
    result.truth.basePtr[i]=float32(ord(float64(r.nextF32())<sigmoid(z)))
    let margin=3*z+0.8
    result.scores.basePtr[i]=float32(margin)
    result.raw.basePtr[i]=float32(sigmoid(margin))

echo "case,threads,run,fit_ms,predict_ms,log_loss_or_auc,brier_or_ap"
withContext(ctx):
  let cal=generate(15_000,41)
  let test=generate(100_000,42)
  for run in -1..<reps:
    var start=getMonoTime()
    let platt=fitPlattScaling(cal.scores,cal.truth)
    let plattFit=ms(start)
    start=getMonoTime()
    let pp=applyPlattScaling(platt,test.scores)
    let plattPred=ms(start)
    start=getMonoTime()
    let iso=fitIsotonicCalibration(cal.scores,cal.truth)
    let isoFit=ms(start)
    start=getMonoTime()
    let ip=applyIsotonicCalibration(iso,test.scores)
    let isoPred=ms(start)
    doAssert platt.converged
    let baseline=binaryLogLoss(test.raw,test.truth)
    let pl=binaryLogLoss(pp,test.truth); let il=binaryLogLoss(ip,test.truth)
    doAssert pl<baseline and il<baseline
    if run>=0:
      echo "raw,",threads,",",run,",0,0,",baseline,",",brier(test.raw,test.truth)
      echo "platt,",threads,",",run,",",plattFit,",",plattPred,",",pl,",",brier(pp,test.truth)
      echo "isotonic,",threads,",",run,",",isoFit,",",isoPred,",",il,",",brier(ip,test.truth)
  let n=20_000; let c=8
  let scores=empty([n,c]); let labels=empty([n,1])
  let rng=newRng(721)
  var order=newSeq[int](c)
  for k in 0..<c: order[k]=k*3-5
  for i in 0..<n:
    let k=int(rng.nextBounded(uint32(c)))
    labels.basePtr[i]=float32(order[k])
    for j in 0..<c:
      scores.basePtr[i*c+j]=float32(rng.nextBounded(1000))/1000+float32(ord(k==j))*0.25
  proc separate():tuple[auc,ap:float64] =
    let s=empty([n]); let y=empty([n])
    for k in 0..<c:
      for i in 0..<n:
        s.basePtr[i]=scores.basePtr[i*c+k]; y.basePtr[i]=float32(ord(int(labels.basePtr[i])==order[k]))
      result.auc+=rocAuc(s,y)/float64(c)
      result.ap+=averagePrecision(s,y)/float64(c)
  proc combined():tuple[auc,ap:float64] =
    let r=multiclassRanking(scores,labels,order,includeMicro=false)
    (r.macroAverage.scores.rocAuc,r.macroAverage.scores.averagePrecision)
  for run in -1..<reps:
    var old,new:tuple[auc,ap:float64]
    var t1,t2:float64
    if run mod 2==0:
      let t=getMonoTime(); old=separate(); t1=ms(t)
      let u=getMonoTime(); new=combined(); t2=ms(u)
    else:
      let t=getMonoTime(); new=combined(); t2=ms(t)
      let u=getMonoTime(); old=separate(); t1=ms(u)
    doAssert abs(old.auc-new.auc)<1e-10 and abs(old.ap-new.ap)<1e-10
    if run>=0:
      echo "ranking_separate,",threads,",",run,",0,",t1,",",old.auc,",",old.ap
      echo "ranking_combined,",threads,",",run,",0,",t2,",",new.auc,",",new.ap
shutdown(ctx)
