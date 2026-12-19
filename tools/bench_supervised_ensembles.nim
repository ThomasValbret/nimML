## Synthetic quality and wall-clock measurements; fit excludes data construction.
import std/[monotimes,times,os,strutils,math]
import nimml
let threads=if paramCount()>0: parseInt(paramStr(1)) else: 4
let reps=if paramCount()>1: parseInt(paramStr(2)) else: 5
let ctx=newExecutionContext(threads=threads,backend=backendAuto,deterministic=true)
proc ms(start:MonoTime):float64 = float64(inNanoseconds(getMonoTime()-start))/1e6
proc digest(t:Tensor):uint64 =
  result=14695981039346656037'u64
  for i in 0..<t.numel:
    result=(result xor uint64(cast[uint32](t.basePtr[i])))*1099511628211'u64
proc record(name:string;r:int;fit,pred,quality:float64;epochs:int;violation:float64;checksum:uint64) =
  if r>=0: echo name,",",threads,",",r,",",fit,",",pred,",",quality,",",epochs,",",violation,",",checksum
echo "case,threads,run,fit_ms,predict_ms,accuracy_or_mse,epochs,max_kkt_violation,checksum"
withContext(ctx):
  let n=512; let d=256; let nq=4096
  let x=zeros([n,d]); let y=zeros([n,1])
  let q=zeros([nq,d]); let qy=zeros([nq,1])
  # A signed signal with sparse irrelevant features; disjoint seed streams.
  proc gen(a,b:Tensor;seed:uint64) =
    let r=newRng(seed)
    for i in 0..<a.shape[0]:
      let s=if r.nextU32() mod 2==0: -1'f32 else: 1'f32
      a.basePtr[i*d]=s
      b.basePtr[i]=s
      for j in 1..<d:
        if r.nextU32() mod 100<2: a.basePtr[i*d+j]=Scalar(int(r.nextU32() mod 3)-1)*0.125
  gen(x,y,42); gen(q,qy,43)
  let csr=toCSR(x); let qc=toCSR(q)
  proc svmBench(sparse:bool;run:int):Tensor =
    let start=getMonoTime()
    let m=if sparse: fitLinearSVM(csr,y,maxEpochs=100,tol=1e-3,biasScale=0,rng=newRng(7))
          else: fitLinearSVM(x,y,maxEpochs=100,tol=1e-3,biasScale=0,rng=newRng(7))
    let fit=ms(start); let pstart=getMonoTime()
    result=if sparse: predictLinearSVM(m,qc) else: predictLinearSVM(m,q)
    let pred=ms(pstart); let stat=svmDiagnostics(m)[0]
    record(if sparse: "svm_csr" else: "svm_dense",run,fit,pred,labelAccuracy(result,qy),stat.epochs,stat.maxViolation,digest(result))
  for i in -1..<reps:
    var a,b:Tensor
    if i mod 2==0: a=svmBench(false,i); b=svmBench(true,i)
    else: b=svmBench(true,i); a=svmBench(false,i)
    doAssert digest(a)==digest(b)
  # Additive nonlinear regression; fixed holdout, deliberately unequal capacity.
  let tx=zeros([1024,8]); let ty=zeros([1024,1])
  let vx=zeros([2048,8]); let vy=zeros([2048,1])
  proc generate(a,b:Tensor;seed:uint64) =
    let r=newRng(seed)
    for i in 0..<a.shape[0]:
      var target=0'f32
      for j in 0..<8:
        let v=Scalar(int(r.nextU32() mod 201)-100)/100
        a.basePtr[i*8+j]=v
        if j<4: target+=Scalar(j+1)*(if v>0: 1'f32 else: -1'f32)
      b.basePtr[i]=target
  generate(tx,ty,77); generate(vx,vy,78)
  proc treeBench(boost:bool;run:int) =
    let start=getMonoTime()
    var t:DecisionTree; var b:GradientBoostRegressor
    if boost: b=fitGradientBoostRegressor(tx,ty,nEstimators=30,maxDepth=2,learningRate=0.3)
    else: t=fitDecisionTree(tx,ty,tkRegress,maxDepth=2)
    let fit=ms(start); let pstart=getMonoTime()
    let pred=if boost: predictGradientBoostRegressor(b,vx) else: predictTree(t,vx)
    let duration=ms(pstart)
    record(if boost: "boost_30_depth2" else: "tree_depth2",run,fit,duration,meanSquaredError(pred,vy),0,0,digest(pred))
  for i in -1..<reps:
    if i mod 2==0: treeBench(false,i); treeBench(true,i)
    else: treeBench(true,i); treeBench(false,i)
shutdown(ctx)
