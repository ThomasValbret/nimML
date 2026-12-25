import std/[json, math, os]
import nimml/core/[tensor, dtype, autograd, alloc]
import nimml/nn/typed_mlp
import nimml/optim/typed_optimizer
import nimml/runtime/execution_context

template reject(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

let fixture = parseFile("tests/fixtures/typed_mlp.json")
var observations = newJArray()
var count32,count64: int
var max32,max64: float64
proc strict[F: SomeFloat](_: typedesc[F]): ParameterPrecision =
  let d = dtypeOf(F)
  parameterPrecision(d,d,d,d,d)

proc loadTensor[F: SomeFloat](a: JsonNode; shape: openArray[int]; _: typedesc[F]): TensorOf[F] =
  result = emptyOf[F](shape)
  doAssert result.numel == a.len
  for i in 0..<a.len: result.basePtr[i] = F(a[i].getFloat())

proc arrayJson[F: SomeFloat](t: TensorOf[F]; divisor=1.0): JsonNode =
  result = newJArray()
  for i in 0..<t.numel: result.add(%(float64(t.basePtr[i])/divisor))

proc checkRow[F: SomeFloat](got,refRow: JsonNode; _: typedesc[F]) =
  doAssert got.len==refRow.len
  for k,ex in refRow:
    let a=got[k]
    doAssert a.len==ex.len
    for i in 0..<a.len:
      let x=a[i].getFloat()
      let y=ex[i].getFloat()
      let delta=abs(x-y)
      doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
      when F is float64:
        inc count64
        max64=max(max64,delta)
        doAssert delta<=5e-12*max(1.0,abs(y)), k & " " & $x & " != " & $y
      else:
        inc count32
        max32=max(max32,delta)
        doAssert delta<=3e-5*max(1.0,abs(y)), k & " " & $x & " != " & $y

proc activation(s: string): TypedActivation =
  case s
  of "relu": taRelu
  of "tanh": taTanh
  of "sigmoid": taSigmoid
  of "identity": taIdentity
  else: raise newException(ValueError,"fixture activation")

proc runCases[F: SomeFloat](_: typedesc[F]) =
  for c in fixture["cases"]:
    let ni=c["dims"][0].getInt()
    let nh=c["dims"][1].getInt()
    let no=c["dims"][2].getInt()
    let shapes = @[@[ni,nh],@[nh],@[nh,no],@[no]]
    let kind = c["kind"].getStr()
    let cfg = if kind=="sgd": typedSgdConfig(0.03125,0.5,0.0625)
              else:typedAdamWConfig(0.03125,0.75,0.875,0.0009765625,0.0625)
    for mode in [tdmManual,tdmAutograd]:
      var ps: seq[TypedParameter]
      for i in 0..3:
        ps.add(newTypedParameter("p." & $i,loadTensor(c["initial"][i],shapes[i],F),strict(F)))
      let model=newTypedMlp([typedDense(ps[0],ps[1],activation(c["acts"][0].getStr())),
                              typedDense(ps[2],ps[3],activation(c["acts"][1].getStr()))],F)
      let opt=newTypedOptimizer(cfg,model.parameters)
      for i in 0..<c["batches"].len:
        let b=c["batches"][i]
        let n=b["batch"].getInt()
        let x=loadTensor(b["x"],[n,ni],F)
        let y=loadTensor(b["y"],[n,no],F)
        let batch=model.accumulateMse(x,y,mode,8.0,true)
        doAssert batch.status==tbAccepted
        doAssert batch.elements==n*no and not batch.prediction.requiresGrad
        let divisor=8.0*float64(batch.elements)
        var row=newJObject()
        row["prediction"]=arrayJson(batch.prediction)
        row["loss"] = %*[float64(batch.sumSquared)/float64(batch.elements)]
        row["dx"]=arrayJson(batch.inputGradient,divisor)
        for k,p in ps:
          row["grad" & $k]=arrayJson(p.gradientAs(F),divisor)
        doAssert opt.step(lossScale=8,divisor=float64(batch.elements)).status==typedApplied
        for k,p in ps:
          row["weight" & $k]=arrayJson(p.masterAs(F))
          row["m" & $k]=arrayJson(opt.momentAs(p,false,F))
          row["step" & $k] = %*[opt.stepCount(p)]
          doAssert opt.stepCount(p)==uint64(i+1) and not p.hasGradient
          if kind=="adamw": row["v" & $k]=arrayJson(opt.momentAs(p,true,F))
        checkRow(row,c["oracle"][i],F)
        observations.add(%*{"case":c["name"].getStr(),"dtype":(if F is float64:"f64" else:"f32"),
          "mode":(if mode==tdmManual:"manual" else:"autograd"),"step":i+1,"values":row})

runCases(float64)
runCases(float32)

proc p64(key: string; shape: openArray[int]; x: float64; trainable=true): TypedParameter =
  newTypedParameter(key,fullOf[float64](shape,x),strict(float64),trainable)

block tiedAndMicrobatch:
  for mode in [tdmManual,tdmAutograd]:
    let w=p64("w",[1,1],2)
    let b=p64("b",[1],0,false)
    let m=newTypedMlp([typedDense(w,b),typedDense(w,b)],float64)
    doAssert m.parameters.len==2
    let opt=newTypedOptimizer(typedSgdConfig(0.125),m.parameters)
    let x=fullOf[float64]([3,1],1)
    let y=zerosOf[float64]([3,1])
    # Each example: yhat=4, dLoss/dw=32; 3 examples / 3.
    let a=m.accumulateMse(x.slice(0,0,1),y.slice(0,0,1),mode,2)
    let z=m.accumulateMse(x.slice(0,1,3),y.slice(0,1,3),mode,2)
    doAssert a.status==tbAccepted and z.status==tbAccepted
    doAssert w.gradientAs(float64)[0,0]==192 and not b.hasGradient
    doAssert opt.step(lossScale=2,divisor=3).updated==1
    doAssert w.masterAs(float64)[0,0] == -2 and opt.stepCount(w)==1
    doAssert b.masterAs(float64)[0]==0 and opt.stepCount(b)==0
    reject: discard newTypedMlp([typedDense(w,p64("w",[1],0))],float64)

block scopeAndOverflow:
  let w=p64("w",[1,1],2)
  let b=p64("b",[1],0)
  let model=newTypedMlp([typedDense(w,b)],float64)
  let opt=newTypedOptimizer(typedSgdConfig(),model.parameters)
  var expired: TypedRead[float64]
  withTypedReads(model.parameters,float64,proc(r: seq[TypedRead[float64]]) =
    expired=r[0]
    reject: discard opt.step()
    let x=onesOf[float64]([1,1])
    resetTensorAllocationCount()
    doAssert readParameterMatmul(r[0],x)[0,0]==2
    doAssert tensorAllocationCount()==1 # only result, no weight clone
    let gs = @[fullOf[float64]([1,1],1.0),fullOf[float64]([1],Inf)]
    doAssert not commitReadGradients(r,gs)
    doAssert not w.hasGradient and not b.hasGradient
    reject: discard readParameterMatmul(r[1],x,true)
    reject: w.zeroGrad()
    reject: w.accumulateGrad(x)
    doAssert commitReadGradients(r,@[x,zerosOf[float64]([1])])
    reject: discard commitReadGradients(r,@[x,zerosOf[float64]([1])]))
  w.zeroGrad(); b.zeroGrad()
  reject: discard readParameterMatmul(expired,onesOf[float64]([1,1]))
  let x=onesOf[float64]([1,1])
  let y=zerosOf[float64]([1,1])
  let bad=fullOf[float64]([1,1],Inf)
  doAssert model.accumulateMse(x,y).status==tbAccepted
  let before=opt.typedSnapshot()
  for mode in [tdmManual,tdmAutograd]:
    doAssert model.accumulateMse(x,bad,mode).status==tbNonFinite
    doAssert opt.typedSnapshot()==before
  reject: discard model.trainMseStep(opt,x,y)
  w.zeroGrad(); b.zeroGrad()
  let train=model.trainMseStep(opt,x,y,tdmAutograd,2.0)
  doAssert train.update.status==typedApplied
  doAssert abs(w.masterAs(float64)[0,0]-1.96)<1e-15
  # Scope always closes when caller raises.
  reject:
    withTypedReads(model.parameters,float64,proc(r: seq[TypedRead[float64]]) =
      raise newException(ValueError,"intentional"))
  doAssert opt.step().status==typedNoGradient

block resume:
  let w=p64("w",[1,1],0.7)
  let b=p64("b",[1],-0.1)
  let model=newTypedMlp([typedDense(w,b,taTanh),typedDense(w,b)],float64)
  let opt=newTypedOptimizer(typedAdamWConfig(),model.parameters)
  let x=fullOf[float64]([2,1],0.8)
  let y=fullOf[float64]([2,1],0.2)
  doAssert model.trainMseStep(opt,x,y,tdmManual).update.status==typedApplied
  doAssert model.accumulateMse(x,y,tdmAutograd).status==tbAccepted
  let resumed=restoreTypedOptimizer(parseJson($opt.typedSnapshot()))
  let rp=resumed.parameters
  let model2=newTypedMlp([typedDense(rp[0],rp[1],taTanh),typedDense(rp[0],rp[1])],float64)
  doAssert resumed.step(divisor=2).status==typedApplied
  doAssert opt.step(divisor=2).status==typedApplied
  doAssert resumed.typedSnapshot()==opt.typedSnapshot()
  for mode in [tdmAutograd,tdmManual]:
    doAssert model.trainMseStep(opt,x,y,mode).update.status==typedApplied
    doAssert model2.trainMseStep(resumed,x,y,mode).update.status==typedApplied
    doAssert resumed.typedSnapshot()==opt.typedSnapshot()

block memoryRollback:
  let w=p64("large",[64,64],0.01)
  let b=p64("b",[64],0)
  let model=newTypedMlp([typedDense(w,b,taTanh)],float64)
  let opt=newTypedOptimizer(typedAdamWConfig(),model.parameters)
  let x=onesOf[float64]([8,64])
  let y=zerosOf[float64]([8,64])
  let before=opt.typedSnapshot()
  for mode in [tdmManual,tdmAutograd]:
    let ctx=newExecutionContext(threads=1,memoryLimit=20000)
    var rejected=false
    try:
      withContext(ctx):
        try: discard model.accumulateMse(x,y,mode)
        except MemoryLimitError: rejected=true
      doAssert rejected and memoryUsed(ctx)==0
    finally: shutdown(ctx)
    doAssert opt.typedSnapshot()==before
    doAssert opt.step().status==typedNoGradient

block strided:
  let w=p64("w",[2,2],0.5)
  let b=p64("b",[2],0)
  let m=newTypedMlp([typedDense(w,b)],float64)
  let xx=fullOf[float64]([2,3],2).transpose
  let yy=zerosOf[float64]([2,3]).transpose
  let got=m.accumulateMse(xx,yy,tdmAutograd)
  doAssert got.status==tbAccepted and got.sumSquared==24
  doAssert xx[0,0]==2 and yy[0,0]==0

block accumulatedOverflow:
  let w=p64("w",[1,1],2)
  let b=p64("b",[1],0)
  let opt=newTypedOptimizer(typedSgdConfig(),[w,b])
  b.accumulateGrad(fullOf[float64]([1],1e308))
  let before=opt.typedSnapshot()
  withTypedReads([w,b],float64,proc(r: seq[TypedRead[float64]]) =
    doAssert not commitReadGradients(r,@[onesOf[float64]([1,1]),fullOf[float64]([1],1e308)]))
  doAssert opt.typedSnapshot()==before

block saturatedOverflow:
  let w=p64("huge",[1,1],1e308)
  let b=p64("bias",[1],0)
  let m=newTypedMlp([typedDense(w,b,taTanh)],float64)
  for mode in [tdmManual,tdmAutograd]:
    let res=m.accumulateMse(fullOf[float64]([1,1],2),zerosOf[float64]([1,1]),mode)
    doAssert res.status==tbNonFinite and not w.hasGradient and not b.hasGradient

block finiteDifference:
  let w=p64("w",[1,1],0.7)
  let b=p64("b",[1],-0.2)
  let m=newTypedMlp([typedDense(w,b,taTanh)],float64)
  let x=fullOf[float64]([1,1],0.4)
  let target=fullOf[float64]([1,1],0.1)
  let ba=m.accumulateMse(x,target,tdmAutograd,1.0,true)
  doAssert ba.status==tbAccepted
  proc evaluate(t: float64): float64 =
    let model=newTypedMlp([typedDense(p64("w",[1,1],t),p64("b",[1],-0.2),taTanh)],float64)
    let z=model.predict(x)[0,0]-0.1
    z*z
  let epsilon=1e-6
  let fd=(evaluate(0.7+epsilon)-evaluate(0.7-epsilon))/(2*epsilon)
  doAssert abs(w.gradientAs(float64)[0,0]-fd)<1e-9

block noFp32Transit:
  let w=p64("w",[1,1],1.0+pow(2.0,-40.0))
  let b=p64("b",[1],0)
  let m=newTypedMlp([typedDense(w,b)],float64)
  doAssert m.predict(onesOf[float64]([1,1]))[0,0]==1.0+pow(2.0,-40.0)
  reject: discard newTypedMlp([typedDense(w,b)],float32)

block accounted:
  let ctx=newExecutionContext(threads=1,memoryLimit=2*1024*1024)
  proc run() =
    withContext(ctx):
      let w=p64("w",[64,64],0.01)
      let b=p64("b",[64],0)
      let m=newTypedMlp([typedDense(w,b,taTanh)],float64)
      let x=onesOf[float64]([8,64])
      resetTensorAllocationCount()
      let pred=m.predict(x)
      doAssert pred.numel==512 and tensorAllocationCount()==1
      let opt=newTypedOptimizer(typedAdamWConfig(),m.parameters)
      for mode in [tdmManual,tdmAutograd]:
        doAssert m.trainMseStep(opt,x,zerosOf[float64]([8,64]),mode).update.status==typedApplied
  try:
    run()
    doAssert memoryUsed(ctx)==0,"typed MLP leaked accounted tensors"
  finally: shutdown(ctx)

if paramCount()>0: writeFile(paramStr(1),$observations & "\n")
echo "PASS typed MLP: FP64 values=",count64," max_abs=",max64,
  "; FP32 values=",count32," max_abs=",max32,
  "; manual/autograd, scoped no-copy forward, ties/frozen, microbatches, atomic gradient rejection, FD, memory"
