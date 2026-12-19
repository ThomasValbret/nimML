## Synthetic CSR/dense comparison and same-statistics matrix-fit benchmark.
## Run with argument 1 or 4 for explicit context budget; rows are raw samples.
import std/[monotimes,times,os,strutils,math]
import nimml

let reps=if paramCount()>1: parseInt(paramStr(2)) else: 7
let threads=if paramCount()>0: parseInt(paramStr(1)) else: 4
let ctx=newExecutionContext(threads=threads,backend=backendAuto)
proc digest(t:Tensor):uint64 =
  result=14695981039346656037'u64
  for i in 0..<t.numel:
    result=(result xor uint64(cast[uint32](t.basePtr[i])))*1099511628211'u64
proc measure(caseName,methodName:string;run:int;f:proc():Tensor) =
  let before=getMonoTime()
  let outp=f()
  let h=digest(outp)
  let ms=float64(inNanoseconds(getMonoTime()-before))/1e6
  if run>=0: echo caseName,",",threads,",",methodName,",",run,",",ms,",",h
proc compare(name:string; a,b:proc():Tensor) =
  let first=a(); let second=b()
  doAssert first.shape==second.shape
  for i in 0..<first.numel:
    doAssert first.basePtr[i]==second.basePtr[i],
      name & " checksum comparison " & $i
  for i in -1..<reps:
    if i mod 2==0:
      measure(name,"first",i,a); measure(name,"second",i,b)
    else:
      measure(name,"second",i,b); measure(name,"first",i,a)
echo "case,threads,method,run,ms,checksum"
withContext(ctx):
  # Values are integer multiples of binary fractions, so reductions match.
  for density in [1,5,20,100,500]:
    let n=4096; let d=512
    let x=zeros([n,d])
    let rng=newRng(42)
    for i in 0..<x.numel:
      if int(rng.nextU32() mod 1000)<density:
        x.basePtr[i]=Scalar(int(rng.nextU32() mod 7)+1)
    let sparse=toCSR(x)
    for k in [1,8,32]:
      let rhs=full([d,k],0.125)
      let name="spmm_" & $n & "_" & $d & "_" & $k & "_permille" & $density &
        "_nnz" & $sparse.nnz
      compare(name,
        proc():Tensor =
          result=zeros([n,k]); matmul(result,x,rhs),
        proc():Tensor=csrMatmul(sparse,rhs))
  for (n,d) in [(128,8),(2048,32),(8192,128)]:
    let x=empty([n,d])
    let r=newRng(123)
    for i in 0..<x.numel: x.basePtr[i]=Scalar(r.nextU32() mod 257)
    let ds=tensorDataset(x,zeros([n,1]))
    compare("standardize_" & $n & "_" & $d,
      proc():Tensor=fitStandardize(ds).std,
      proc():Tensor=fitStandardizeMatrix(x).std)
    compare("minmax_" & $n & "_" & $d,
      proc():Tensor=fitMinMax(ds).hi,
      proc():Tensor=fitMinMaxMatrix(x).hi)
shutdown(ctx)
