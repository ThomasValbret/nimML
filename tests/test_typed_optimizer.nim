import std/[json, math]
import nimml/core/[tensor, dtype, autograd, alloc]
import nimml/ops/autograd64
import nimml/optim/typed_optimizer
import nimml/runtime/execution_context
import nimml/backend/cpu_features

template reject(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

var comparisons = 0
var peak = 0.0
proc close(x,y: float64; tol = 2e-15) =
  doAssert classify(x) notin {fcNan,fcInf,fcNegInf}
  inc comparisons
  peak = max(peak,abs(x-y))
  doAssert abs(x-y) <= tol*max(1.0,abs(y)), $x & " != " & $y

let oracle = parseFile("tests/fixtures/typed_optimizer.json")
let p64 = parameterPrecision(dtFloat64,dtFloat64,dtFloat64,dtFloat64,dtFloat64)
let p32 = parameterPrecision()
for kind in ["sgd","adamw"]:
  let config = if kind == "sgd": typedSgdConfig(0.03125,0.5,0.0625)
               else: typedAdamWConfig(0.03125,0.75,0.875,0.0009765625,0.0625)
  let p = newTypedParameter("layer.W",fullOf[float64]([1],1.234567890123456),p64)
  let o = newTypedOptimizer(config,[p,p])
  doAssert o.parameters.len == 1
  for i in 0..<oracle[kind].len:
    let row = oracle[kind][i]
    p.accumulateGrad(fullOf[float64]([1],row["grad"].getFloat*8))
    p.accumulateGrad(fullOf[float64]([1],row["grad"].getFloat*8))
    resetTensorAllocationCount()
    doAssert o.step(lossScale=8,divisor=2).status == typedApplied
    doAssert tensorAllocationCount() == 0
    close(p.masterAs(float64)[0],row["weight"].getFloat)
    close(o.momentAs(p,false,float64)[0],row["m"].getFloat)
    if kind == "adamw": close(o.momentAs(p,true,float64)[0],row["v"].getFloat)
    doAssert o.stepCount(p) == uint64(i+1) and not p.hasGradient
    let snapshot = o.typedSnapshot()
    doAssert restoreTypedOptimizer(parseJson($snapshot)).typedSnapshot() == snapshot
  doAssert o.step().status == typedNoGradient
  let before = o.typedSnapshot()
  p.accumulateGrad(fullOf[float32]([1],0.125'f32))
  let r = restoreTypedOptimizer(parseJson($o.typedSnapshot()))
  doAssert r.step().status == typedApplied and o.step().status == typedApplied
  doAssert r.typedSnapshot() == o.typedSnapshot()
  doAssert before != o.typedSnapshot()

# Every storage/master/gradient/state/compute assignment. Dyadic update
# and momentum exercise independently typed storage with exact expectations.
var combinations=0
for storage in [dtFloat16,dtBFloat16,dtFloat32,dtFloat64]:
  for master in [dtFloat32,dtFloat64]:
    for gradient in [dtFloat32,dtFloat64]:
      for state in [dtFloat32,dtFloat64]:
        for compute in [dtFloat32,dtFloat64]:
          let spec = parameterPrecision(storage,master,gradient,state,compute)
          let p = if master == dtFloat32: newTypedParameter("p",fullOf[float32]([1],4'f32),spec)
                  else: newTypedParameter("p",fullOf[float64]([1],4.0),spec)
          let o = newTypedOptimizer(typedSgdConfig(0.5,0.5),[p])
          p.accumulateGrad(fullOf[float64]([1],2.0))
          resetTensorAllocationCount()
          doAssert o.step().status == typedApplied
          doAssert tensorAllocationCount() == 0
          p.accumulateGrad(fullOf[float32]([1],2'f32))
          resetTensorAllocationCount()
          doAssert o.step().status == typedApplied
          doAssert tensorAllocationCount() == 0
          close(if master==dtFloat32: float64(p.masterAs(float32)[0]) else: p.masterAs(float64)[0],1.5)
          case storage
          of dtFloat16: close(toFloat64(p.valueAs(Float16)[0]),1.5)
          of dtBFloat16: close(toFloat64(p.valueAs(BFloat16)[0]),1.5)
          of dtFloat32: close(float64(p.valueAs(float32)[0]),1.5)
          of dtFloat64: close(p.valueAs(float64)[0],1.5)
          else: doAssert false
          close(if state==dtFloat32: float64(o.momentAs(p,false,float32)[0]) else:o.momentAs(p,false,float64)[0],3.0)
          doAssert restoreTypedOptimizer(parseJson($o.typedSnapshot())).typedSnapshot()==o.typedSnapshot()
          let adam = newTypedOptimizer(typedAdamWConfig(0.5,0.0,0.0,1.0,0.0),[p])
          p.accumulateGrad(fullOf[float64]([1],1.0))
          resetTensorAllocationCount()
          doAssert adam.step().status == typedApplied
          doAssert tensorAllocationCount() == 0
          close(if master==dtFloat32: float64(p.masterAs(float32)[0]) else: p.masterAs(float64)[0],1.25)
          close(if state==dtFloat32: float64(adam.momentAs(p,true,float32)[0]) else:adam.momentAs(p,true,float64)[0],1.0)
          doAssert restoreTypedOptimizer(parseJson($adam.typedSnapshot())).typedSnapshot()==adam.typedSnapshot()
          inc combinations

block mixedAdam:
  # FP64 arithmetic with explicitly rounded binary32 moments, half values.
  let p = newTypedParameter("mixed",fullOf[float64]([1],1.234567890123456),
    parameterPrecision(dtFloat16,dtFloat64,dtFloat64,dtFloat32,dtFloat64))
  let o = newTypedOptimizer(typedAdamWConfig(0.03125,0.75,0.875,0.0009765625,0.0625),[p])
  for row in oracle["adamw"]:
    p.accumulateGrad(fullOf[float64]([1],row["grad"].getFloat))
    doAssert o.step().status == typedApplied
    close(p.masterAs(float64)[0],row["weight"].getFloat,2e-8)
    close(float64(o.momentAs(p,false,float32)[0]),row["m"].getFloat,1e-8)
    close(float64(o.momentAs(p,true,float32)[0]),row["v"].getFloat,1e-8)

block precisionRetention:
  let initial = 1.0+pow(2.0,-40.0)
  let p = newTypedParameter("wide",fullOf[float64]([1],initial),p64)
  let o = newTypedOptimizer(typedSgdConfig(0.5),[p])
  p.accumulateGrad(fullOf[float64]([1],pow(2.0,-40.0)))
  doAssert o.step().status == typedApplied
  doAssert p.masterAs(float64)[0] == 1.0+pow(2.0,-41.0)
  reject: discard p.masterAs(float32)

block atomic:
  let a = newTypedParameter("a",onesOf[float32]([1]),p32)
  let half = parameterPrecision(dtFloat16,dtFloat64,dtFloat64,dtFloat32,dtFloat64)
  let b = newTypedParameter("b",fullOf[float64]([1],65504.0),half)
  let f = newTypedParameter("frozen",onesOf[float64]([1]),p64,false)
  let o = newTypedOptimizer(typedSgdConfig(1.0,0.5),[a,a,b,f])
  reject: f.accumulateGrad(onesOf[float64]([1]))
  reject: discard newTypedOptimizer(typedSgdConfig(),[a,newTypedParameter("a",onesOf[float32]([1]),p32)])
  a.accumulateGrad(onesOf[float32]([1]))
  b.accumulateGrad(fullOf[float64]([1],-1000.0)) # late compact overflow
  let snapshot = o.typedSnapshot()
  doAssert o.step().status == typedSkippedNonFinite
  doAssert o.typedSnapshot() == snapshot
  b.zeroGrad()
  b.accumulateGrad(fullOf[float64]([1],NaN))
  let nanSnapshot = o.typedSnapshot()
  doAssert o.step().failedKey == "b" and o.typedSnapshot() == nanSnapshot
  doAssert restoreTypedOptimizer(parseJson($nanSnapshot)).typedSnapshot() == nanSnapshot
  b.zeroGrad()
  b.accumulateGrad(fullOf[float64]([1],1e100)) # moment FP32 overflow
  let momentSnapshot = o.typedSnapshot()
  doAssert o.step().status == typedSkippedNonFinite and o.typedSnapshot() == momentSnapshot
  b.zeroGrad()
  doAssert o.step().updated == 1
  doAssert o.stepCount(a)==1 and o.stepCount(b)==0 and o.stepCount(f)==0
  doAssert f.masterAs(float64)[0]==1
  let malformed = o.typedSnapshot()
  malformed["owners"][0]["weights"] = %*["not hex!"]
  reject: discard restoreTypedOptimizer(malformed)

block traced:
  let p = newTypedParameter("tracked",fullOf[float64]([1],2.0),
    parameterPrecision(dtBFloat16,dtFloat64,dtFloat64,dtFloat64,dtFloat64))
  let o = newTypedOptimizer(typedSgdConfig(0.25),[p])
  let a = p.trackedValue(float64)
  let stale = p.trackedValue(float64)
  backward(sumT(a.tensor*a.tensor))
  backward(sumT(stale.tensor*stale.tensor))
  p.accumulateTracked(a)
  reject: p.accumulateTracked(a)
  doAssert o.step().status == typedApplied
  doAssert p.masterAs(float64)[0] == 1
  reject: p.accumulateTracked(stale)

block viewAndZeroAfter:
  let initial = fullOf[float64]([2,2],2.0)
  initial[0,1] = 4
  let p = newTypedParameter("view",initial.transpose,p64)
  doAssert p.masterAs(float64)[1,0] == 4
  let g = fullOf[float64]([2,2],1.0)
  g[0,1] = 2
  p.accumulateGrad(g.transpose)
  let o = newTypedOptimizer(typedSgdConfig(0.5),[p])
  doAssert o.step(zeroAfter=false).status==typedApplied and p.hasGradient
  doAssert p.masterAs(float64)[1,0] == 3
  p.zeroGrad()
  doAssert o.step().status == typedNoGradient
  var snapshot = p.masterAs(float64)
  snapshot[1,0] = 999
  doAssert p.masterAs(float64)[1,0] == 3

block memory:
  let ctx = newExecutionContext(memoryLimit=4*1024*1024)
  proc run() =
    withContext(ctx):
      let init = onesOf[float32]([1024])
      resetTensorAllocationCount()
      let p = newTypedParameter("same",init,p32)
      doAssert tensorAllocationCount()==2 # same dtype shares storage and master
      let f = newTypedParameter("frozen",init,p32,false)
      let o = newTypedOptimizer(typedAdamWConfig(),[p,f])
      p.accumulateGrad(init)
      resetTensorAllocationCount()
      doAssert o.step().status==typedApplied and tensorAllocationCount()==0
  try:
    run()
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

echo "PASS typed optimizer: ", combinations, " precision combinations; ", comparisons,
  " oracle/dyadic comparisons; max_abs=",peak,
  "; atomic overflow, ties, freezing, autograd, exact resume, zero step allocations"

# Homogeneous SIMD updates must reproduce the existing scalar snapshot
# exactly (including signed zeros, gradient retention, moments, generation,
# tails and resume). Force each safe architecture/pool backend in turn.
proc strictTrajectory[F: SomeFloat](backend: BackendKind; n:int; cfg: TypedOptimizerConfig;
                                  _:typedesc[F]): JsonNode =
  let ctx = newExecutionContext(threads=1,backend=backend,deterministic=true,
                                memoryLimit=8*1024*1024)
  try:
    withContext(ctx):
      let d=dtypeOf(F)
      let s=parameterPrecision(d,d,d,d,d)
      let init=emptyOf[F]([n])
      let grad=emptyOf[F]([n])
      for i in 0..<n:
        init.basePtr[i]=F(float64((i*37 mod 71)-35)/19.0*pow(2.0,float64(i mod 13-6)))
      if n>1: init.basePtr[1]=F(-0.0)
      let p=newTypedParameter("strict",init,s)
      let q=newTypedParameter("frozen",init,s,false)
      let o=newTypedOptimizer(cfg,[p,p,q])
      result=newJArray()
      for t in 0..<5:
        for i in 0..<n:
          grad.basePtr[i]=F(float64(((i+t*13)*11 mod 97)-48)/31.0*pow(2.0,float64(i mod 17-8)))
        if n>2:
          grad.basePtr[2]=F(-0.0)
          when F is float32: grad.basePtr[3]=cast[float32](1'u32)
          else: grad.basePtr[3]=cast[float64](1'u64)
        p.accumulateGrad(grad)
        resetTensorAllocationCount()
        doAssert o.step(lossScale=3.0,divisor=7.0,zeroAfter=t!=1).status==typedApplied
        doAssert tensorAllocationCount()==0
        let stats=lastTypedStepStats()
        doAssert stats.nativeCoefficients+stats.scalarCoefficients==n
        when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
          if ctx.isa!=isaScalar and n>=32:
            doAssert stats.nativeCoefficients==n and stats.isa==ctx.isa
          else:
            doAssert stats.scalarCoefficients==n
        else: doAssert stats.nativeCoefficients==0
        let check=restoreTypedOptimizer(parseJson($o.typedSnapshot()))
        doAssert check.typedSnapshot()==o.typedSnapshot()
        result.add(o.typedSnapshot())
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

proc strictRollback[F: SomeFloat](backend:BackendKind; _:typedesc[F]) =
  let ctx=newExecutionContext(threads=1,backend=backend,deterministic=true)
  try:
    withContext(ctx):
      let d=dtypeOf(F)
      let s=parameterPrecision(d,d,d,d,d)
      let a=newTypedParameter("first",onesOf[F]([65]),s)
      let b=newTypedParameter("last",onesOf[F]([65]),s)
      let o=newTypedOptimizer(typedAdamWConfig(),[a,b])
      for index in [0,31,64]:
        a.zeroGrad(); b.zeroGrad()
        a.accumulateGrad(onesOf[F]([65]))
        let bad=onesOf[F]([65])
        bad.basePtr[index]=F(Inf)
        b.accumulateGrad(bad)
        let before=o.typedSnapshot()
        doAssert o.step().status==typedSkippedNonFinite
        doAssert o.typedSnapshot()==before
      # Finite input but moment square overflow, then successful retry.
      a.zeroGrad(); b.zeroGrad()
      a.accumulateGrad(onesOf[F]([65]))
      let bad=onesOf[F]([65])
      when F is float32: bad.basePtr[64]=1e30'f32
      else: bad.basePtr[64]=1e200
      b.accumulateGrad(bad)
      let before=o.typedSnapshot()
      doAssert o.step().status==typedSkippedNonFinite
      doAssert o.typedSnapshot()==before
      b.zeroGrad(); b.accumulateGrad(onesOf[F]([65]))
      doAssert o.step().status==typedApplied and o.stepCount(a)==1 and o.stepCount(b)==1
  finally: shutdown(ctx)

proc firstSnapshotDifference(a,b: JsonNode; path = "snapshot"): string =
  ## Report a single exact failing coefficient, not thousands of JSON fields.
  if a == b: return ""
  if a.kind != b.kind: return path & ": kind " & $a.kind & " != " & $b.kind
  case a.kind
  of JArray:
    if a.len != b.len: return path & ": length mismatch"
    for i in 0..<a.len:
      let diff = firstSnapshotDifference(a[i],b[i],path & "[" & $i & "]")
      if diff.len > 0: return diff
  of JObject:
    if a.len != b.len: return path & ": field count mismatch"
    for key,value in a:
      if not b.hasKey(key): return path & "." & key & ": missing field"
      let diff = firstSnapshotDifference(value,b[key],path & "." & key)
      if diff.len > 0: return diff
  else: return path & ": scalar=" & $a & ", native=" & $b
  path & ": unequal"

var strictChecks=0
for cfg in [typedSgdConfig(-0.0,0.0,-0.0),typedSgdConfig(0.013,0.0,0.025),typedSgdConfig(0.013,0.83,0.025),
            typedAdamWConfig(0.013,0.83,0.979,1e-8,0.025)]:
  for n in [31,32,33,63,64,65,257]:
    let ref32=strictTrajectory(backendScalar,n,cfg,float32)
    let ref64=strictTrajectory(backendScalar,n,cfg,float64)
    for backend in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
      let actual32 = strictTrajectory(backend,n,cfg,float32)
      doAssert actual32==ref32, "FP32 backend=" & $backend & " n=" & $n &
        " config=" & $cfg & " " & firstSnapshotDifference(ref32,actual32)
      let actual64 = strictTrajectory(backend,n,cfg,float64)
      doAssert actual64==ref64, "FP64 backend=" & $backend & " n=" & $n &
        " config=" & $cfg & " " & firstSnapshotDifference(ref64,actual64)
      strictChecks+=2
for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
  strictRollback(backend,float32)
  strictRollback(backend,float64)
# Mixed precision remains on the prior reference even for vector-sized owners.
let largeMixed=newTypedParameter("largeMixed",onesOf[float64]([65]),
  parameterPrecision(dtFloat16,dtFloat64,dtFloat64,dtFloat32,dtFloat64))
let mixedOpt=newTypedOptimizer(typedAdamWConfig(),[largeMixed])
largeMixed.accumulateGrad(onesOf[float64]([65]))
doAssert mixedOpt.step().status==typedApplied
doAssert lastTypedStepStats().nativeCoefficients==0 and lastTypedStepStats().scalarCoefficients==65
echo "PASS strict optimizer: ",strictChecks," exact snapshot trajectories; vector/tail, mixed fallback, global rollback, zero tensor allocations"
