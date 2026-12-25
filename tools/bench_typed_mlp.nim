## Warm/cold CPU observations, same deterministic input/config across dtypes.
## No claim of PyTorch throughput: comparison is in the reference workflow.
import std/[times, monotimes, math]
import nimml/core/[alloc, tensor, dtype]
import nimml/nn/typed_mlp
import nimml/optim/typed_optimizer
import nimml/ops/typed_reduce
import nimml/backend/dispatch
import nimml/runtime/execution_context

proc filled[F: SomeFloat](shape: openArray[int]; salt: int; _:typedesc[F]): TensorOf[F] =
  result=emptyOf[F](shape)
  for i in 0..<result.numel: result.basePtr[i]=F((i*3+salt) mod 17-8)/F(64)

proc bench[F: SomeFloat](batch,ni,nh,no,threads:int; backend:BackendKind;
                         mode:TypedDiffMode; _:typedesc[F]) =
  let ctx=newExecutionContext(threads=threads,backend=backend,deterministic=true,
                              memoryLimit=64*1024*1024)
  proc run() =
    withContext(ctx):
      let d=dtypeOf(F)
      let spec=parameterPrecision(d,d,d,d,d)
      let w1=newTypedParameter("w1",filled([ni,nh],1,F),spec)
      let b1=newTypedParameter("b1",filled([nh],2,F),spec)
      let w2=newTypedParameter("w2",filled([nh,no],3,F),spec)
      let b2=newTypedParameter("b2",filled([no],4,F),spec)
      let model=newTypedMlp([typedDense(w1,b1,taTanh),typedDense(w2,b2)],F)
      let opt=newTypedOptimizer(typedAdamWConfig(0.001),model.parameters)
      let x=filled([batch,ni],5,F)
      let y=filled([batch,no],6,F)
      let live=memoryUsed(ctx)
      for i in 0..6:
        let phase=if i==0:"first" elif i==1:"warmup" else:"warm"
        resetTensorAllocationCount()
        let start=getMonoTime()
        block:
          let pred=model.predict(x)
          doAssert pred.numel==batch*no
        let predictNs=(getMonoTime()-start).inNanoseconds
        let predictAllocs=tensorAllocationCount()
        let isa=cpuIsaName(lastTypedContractionStats().isa)
        let nativeCells=lastTypedContractionStats().nativeCells
        when compiles(lastTypedContractionStats().tileTasks):
          let tileTasks=lastTypedContractionStats().tileTasks
        else:
          let tileTasks=0
        doAssert predictAllocs==2 # only two activations
        resetTensorAllocationCount()
        let begin=getMonoTime()
        block:
          let res=model.accumulateMse(x,y,mode)
          doAssert res.status==tbAccepted
        let batchNs=(getMonoTime()-begin).inNanoseconds
        let trainAllocs=tensorAllocationCount()
        resetTensorAllocationCount()
        let before=getMonoTime()
        doAssert opt.step(divisor=float64(batch*no)).status==typedApplied
        let stepNs=(getMonoTime()-before).inNanoseconds
        let stepAllocs=tensorAllocationCount()
        when declared(lastTypedStepStats):
          let optStats=lastTypedStepStats()
          let optIsa=cpuIsaName(optStats.isa)
          let optNative=optStats.nativeCoefficients
          let optScalar=optStats.scalarCoefficients
        else:
          # Allows the same harness to run against the exact lot 51A source.
          let optIsa="scalar"
          let optNative=0
          let optScalar=ni*nh+nh+nh*no+no
        doAssert stepAllocs==0
        echo dtypeName(d),",",mode,",",backend,",",isa,",",nativeCells,",",threads,",",
          batch,",",ni,",",nh,",",no,",",phase,",",i,",",predictNs,",",batchNs,",",stepNs,
          ",",predictAllocs,",",trainAllocs,",",stepAllocs,",",live,",",memoryPeakUsed(ctx),",",tileTasks,",",
          optIsa,",",optNative,",",optScalar
  try:
    run()
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

echo "dtype,mode,backend,last_forward_isa,last_forward_native_cells,threads,batch,in,hidden,out,phase,repeat,predict_ns,forward_backward_ns,step_ns,predict_allocs,train_allocs,step_allocs,persistent_reserved_bytes,context_peak_reserved_bytes,last_forward_tile_tasks,optimizer_isa,optimizer_kernel_coefficients,optimizer_reference_coefficients"
for (batch,ni,nh,no) in [(4,16,16,8),(16,64,64,32),(32,128,128,64),(64,256,256,128)]:
  for backend in [backendScalar,backendAuto]:
    for threads in [1,4]:
      for mode in [tdmManual,tdmAutograd]:
        bench(batch,ni,nh,no,threads,backend,mode,float32)
        bench(batch,ni,nh,no,threads,backend,mode,float64)
