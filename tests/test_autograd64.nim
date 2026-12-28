## FP64 forward/VJP, explicit cross-dtype edges, legacy interoperability.
import std/[json, math]
import nimml/core/[tensor, dtype, autograd]
import nimml/ops/[autograd64, elementwise, functional]
import nimml/runtime/execution_context

template reject(body: untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

var count=0
var peak=0.0
proc close(a,b: float64) =
  doAssert classify(a) notin {fcNan,fcInf,fcNegInf}
  peak=max(peak,abs(a-b))
  inc count
  doAssert abs(a-b)<=5e-13*max(1.0,abs(b)), $a & " != " & $b

proc load64(data: JsonNode; sh: openArray[int]): TensorF64 =
  result=parameterOf[float64](sh)
  doAssert result.numel==data.len
  for i in 0..<result.numel: result.basePtr[i]=data[i].getFloat

let fixture=parseFile("tests/fixtures/autograd64.json")
for threads in [1,4]:
  for backend in [backendScalar,backendAuto]:
    let ctx=newExecutionContext(threads=threads,backend=backend,deterministic=true,memoryLimit=16*1024*1024)
    try:
      proc run() =
        withContext(ctx):
          for c in fixture["cases"]:
            let m=c["m"].getInt; let k=c["k"].getInt; let n=c["n"].getInt
            let x=load64(c["x"],[m,k]); let w=load64(c["w"],[k,n]); let b=load64(c["b"],[1,n])
            let z=mm(x,w)+b
            let h=tanh(z)
            let loss=sumT(log(exp(z)+onesOf[float64](z.shape)))+sumT(h*h)+sumT(z*0.125)
            close(loss[0],c["loss"].getFloat)
            for repeat in 1..2:
              backward(loss)
              for pair in [(x.grad,c["dx"]),(w.grad,c["dw"]),(b.grad,c["db"])]:
                doAssert pair[0]!=nil and not pair[0].requiresGrad
                for i in 0..<pair[0].numel: close(pair[0].basePtr[i],float64(repeat)*pair[1][i].getFloat)
            zeroGrad([x,w,b])
            doAssert x.grad==nil and w.grad==nil and b.grad==nil
      run()
      doAssert memoryUsed(ctx)==0,"FP64 graph leaked accounted storage"
    finally: shutdown(ctx)

block views:
  let x=parameterOf[float64]([2,3])
  for i in 0..<6: x.basePtr[i]=float64(i+1)
  let view=x.transpose.slice(0,1,3).contiguous.reshape([4,1]).broadcastTo([4,3])
  backward(sumT(view+view))
  for i in 0..<2:
    for j in 0..<3: close(x.grad[i,j],if j==0: 0.0 else: 6.0)
  zeroGrad(x)
  let neg=unsafeTensorOf(x.unsafeStorage,[6],[-1],5)
  neg.requiresGrad=true
  backward(dotT(neg,neg))
  for i in 0..<6: close(neg.grad[i],2*float64(6-i))
  doAssert x.grad==nil # expert raw view is intentionally not an edge
  let s=parameterOf[float64]([1])
  backward(sumT(s.broadcastTo([0])))
  close(s.grad[0],0)

block cross:
  let x=parameterOf[float32]([1]); x[0]=3'f32
  let y=parameterOf[float64]([1]); y[0]=2.0+pow(2.0,-40.0)
  let p=castTracked(x,float64)
  let t=p*y
  let q=castTracked(t,float32)
  let root32=sumT(q*q+x)
  backward(root32)
  doAssert x.grad[0]==25'f32
  close(y.grad[0],36.0)
  zeroGrad(x); zeroGrad(y)
  # One graph revisits the same FP32 and FP64 nodes through both directions.
  let root64=sumT(castTracked(q+x,float64)+t+t+y)
  backward(root64)
  doAssert x.grad[0]==7'f32
  close(y.grad[0],10.0)
  backward(root64)
  doAssert x.grad[0]==14'f32
  close(y.grad[0],20.0)
  doAssert y[0]!=float64(float32(y[0]))
  doAssert y.to(float32).requiresGrad==false
  let same=castTracked(y,float64)
  doAssert same.requiresGrad and not sameBuffer(same,y)
  noGrad:
    doAssert not castTracked(y,float32).requiresGrad
    doAssert not (y*y).requiresGrad
    doAssert not y.reshape([1,1]).requiresGrad

block vectorSeed:
  let a=parameterOf[float64]([2,2])
  a.basePtr[0]=1; a.basePtr[1]=2; a.basePtr[2]=3; a.basePtr[3]=4
  let x=parameterOf[float64]([2])
  x[0]=5; x[1]=6
  let v=mv(a,x)
  let seed=fullOf[float64]([2],2)
  backward(v,seed)
  for i in 0..<2:
    close(a.grad[i,0],10)
    close(a.grad[i,1],12)
  close(x.grad[0],8)
  close(x.grad[1],12)
  reject: backward(v,onesOf[float64]([1]))
  reject: discard mm(a,onesOf[float64]([3,3]))
  reject: discard a+onesOf[float64]([3])
  reject: discard meanT(zerosOf[float64]([0]))
  zeroGrad(a)
  a.grad=a.detach
  reject: backward(v,seed)
  a.grad=nil

block gradientDestinationSafety:
  let x=parameterOf[float64]([2])
  x.grad=onesOf[float64]([1])
  reject: addGrad(x,onesOf[float64]([2]))
  doAssert x.grad[0]==1
  x.grad=onesOf[float64]([2])
  addGrad(x,x.grad)
  close(x.grad[0],2)

block elementary:
  let a=parameterOf[float64]([2]); a[0]=2; a[1]=4
  let b=parameterOf[float64]([1]); b[0]=2
  backward(sumT(a/b-a+b))
  close(a.grad[0],-0.5); close(a.grad[1],-0.5); close(b.grad[0],0.5)
  zeroGrad(a)
  backward(sumT(sigmoid(a)+relu(-a)))
  for i in 0..<2:
    let p=1.0/(1+math.exp(-a[i]))
    close(a.grad[i],p*(1-p))

block deepChain:
  let x=parameterOf[float64]([1])
  x[0]=1
  var y=x
  for i in 0..<4096: y=y*1.0
  backward(y)
  close(x.grad[0],1)

# Cross graph must not schedule F32 prepared callbacks independently of F64
# consumers: count same-parent branches under 1/4 threads and finite budget.
for threads in [1,4]:
  let ctx=newExecutionContext(threads=threads,deterministic=true,memoryLimit=16*1024*1024)
  try:
    withContext(ctx):
      let x=parameterOf[float32]([8192])
      x.fill(2)
      let a=x*x
      let p=castTracked(a,float64)
      let q=castTracked(p+p,float32)
      backward(sumT(q+a))
      for i in 0..<x.numel: doAssert x.grad[i]==12'f32
  finally: shutdown(ctx)
block rejectCycle:
  let x=parameterOf[float64]([1])
  let y=castTracked(x,float32)
  attachCastOp(x,y,proc(g: TensorF64) {.gcsafe.} = discard)
  reject: backward(x)
  doAssert x.grad==nil and y.grad==nil
  # Break the deliberately illegal strong-reference cycle.
  attachOp(x,newSeq[TensorF64](),nil)

proc callbackBarrier() =
  let ctx=newExecutionContext(threads=4,backend=backendScalar,deterministic=true)
  try:
    withContext(ctx):
      let x=parameterOf[float32]([65537]); x.fill(2)
      let caller=getThreadId()
      let a=zeros(x.shape); let b=zeros(x.shape)
      for t in [a,b]:
        makeParallelOp(t,@[x],proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
          doAssert getThreadId()==caller
          emit(x,g),work=1e6)
      let p=castTracked(a+b,float64)
      let q=castTracked(p+p,float32)
      backward(sumT(q))
      doAssert x.grad[0]==4'f32
      doAssert x.grad[x.numel-1]==4'f32
  finally: shutdown(ctx)
callbackBarrier()
echo "PASS typed FP64 autograd, views, casts, shared branches, repeat, bounds, 4096-node chain: ",count," values max_abs=",peak
