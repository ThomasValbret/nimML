## Direct compact INT8 projection benchmark: no dense weight construction
## or extra code representation, realistic attention/FFN/head dimensions.
## Copy this same file to the preceding revision for ABBA measurements.
import std/[algorithm,monotimes,times,strformat,strutils,sequtils,os]
import nimml

proc elapsed(t: MonoTime): float64 = float64(inNanoseconds(getMonoTime()-t))/1e6
proc median(xs: seq[float64]): float64 =
  var copy = xs
  copy.sort()
  copy[copy.len div 2]

let reps = if paramCount()>0: parseInt(paramStr(1)) else: 3
let threads = if paramCount()>1: parseInt(paramStr(2)) else: min(4,cpuProfileBudget())
let selection = if paramCount()>2: paramStr(3) else: "all"
doAssert reps > 0 and threads > 0
echo "backend,isa,inF,outF,rows,threads,calls,median_ms,samples_ms"
for backend in [backendAvx2,backendAuto]:
  if selection != "all" and selection != $backend: continue
  if backend == backendAvx2 and not hardwareAvx2Fma(): continue
  let ctx = newExecutionContext(threads=threads,backend=backend)
  withContext(ctx):
    for (inf,outf) in [(65,97),(128,512),(256,256),(768,128),(768,768),(768,3072),(3072,768),
                       (1024,4096),(768,32000)]:
      # Packed-only checkpoint-equivalent weights with a deterministic
      # full signed byte range. Avoid initialization/quantization timing.
      var packed = newSeq[int8](inf*outf)
      for j in 0..<packed.len: packed[j] = int8((j*37+j div 17) mod 255-127)
      var scales = newSeq[Scalar](outf)
      let bias = empty([outf])
      for j in 0..<outf:
        scales[j] = Scalar(0.0001+float64(j mod 7)*0.00001)
        bias.basePtr[j] = Scalar(j mod 13-6)*0.001
      let q = quantLinearFromPacked(inf,outf,8,move(packed),@[],move(scales),bias)
      for rows in [1,2,4,8,17,64]:
        if outf >= 32000 and rows > 8: continue
        setGlobalSeed(20261219)
        let x = empty([rows,inf])
        x.randomUniformInPlace(-1,1)
        let y = forward(q,x)
        # Compare singleton and batched arithmetic on every row/channel.
        for i in 0..<rows:
          let refRow = forward(q,x.slice(0,i,i+1))
          for j in 0..<outf:
            let a = y.basePtr[i*outf+j]; let b = refRow.basePtr[j]
            doAssert abs(a-b) <= 2e-6'f32*(1+max(abs(a),abs(b)))
        let calls = max(1,min(100,16_000_000 div (inf*outf*rows)))
        var samples: seq[float64]
        var checksum = 0.0
        for _ in 0..<reps:
          let start = getMonoTime()
          for _ in 0..<calls:
            let output = forward(q,x)
            checksum += float64(output.basePtr[0])
          samples.add(elapsed(start)/float64(calls))
        doAssert checksum == checksum
        let sampleStr = samples.mapIt($it).join(";")
        echo &"{backend},{resolveBackend(backend)},{inf},{outf},{rows},{threads},{calls},{median(samples):.6f},{sampleStr}"
  shutdown(ctx)
