## Direct projection comparison: same deterministic weights/inputs on both
## revisions, no model/sampling/cache effects. Compile on the preceding main.
import std/[algorithm,monotimes,times,strformat,strutils,sequtils,os]
import nimml

proc elapsed(t: MonoTime): float64 = float64(inNanoseconds(getMonoTime()-t))/1e6
proc median(xs: seq[float64]): float64 =
  var copy = xs
  copy.sort()
  copy[copy.len div 2]

let reps = if paramCount()>0: parseInt(paramStr(1)) else: 5
let threads = if paramCount()>1: parseInt(paramStr(2)) else: min(4,cpuProfileBudget())
doAssert reps > 0 and threads > 0
echo "bits,backend,storage,inF,outF,rows,threads,calls,median_ms,samples_ms"
for backend in [backendScalar,backendAuto]:
  let ctx = newExecutionContext(threads=threads,backend=backend)
  withContext(ctx):
    for bits in [4,8]:
      for (inf,outf) in [(65,97),(256,256),(512,1024),(1024,4096)]:
        setGlobalSeed(20261219)
        let q = quantizedLinear(seqLinear(inf,outf),bits)
        # Compare packed INT8 plus imported code-only INT8.
        var layers = @[(q,if bits==8: "packed" else: "codes")]
        if bits == 8:
          layers.add((quantLinearFromPacked(inf,outf,bits,@[],q.codes,q.scales,q.bias),"codes"))
        for (layer,storage) in layers:
          for rows in [1,2,4,8,17]:
            let x = empty([rows,inf])
            x.randomUniformInPlace(-1,1)
            let y = forward(layer,x)
            for i in 0..<rows:
              let refRow = forward(layer,x.slice(0,i,i+1))
              for j in 0..<outf:
                let a = y.basePtr[i*outf+j]; let b = refRow.basePtr[j]
                doAssert abs(a-b) <= 2e-6'f32*(1+max(abs(a),abs(b)))
            # Bound total operations, enough repeated calls for small cases.
            let calls = max(1,min(100,16_000_000 div (inf*outf*rows)))
            var samples: seq[float64]
            var checksum = 0.0
            for _ in 0..<reps:
              let start = getMonoTime()
              for _ in 0..<calls:
                let output = forward(layer,x)
                checksum += float64(output.basePtr[0])
              samples.add(elapsed(start)/float64(calls))
            doAssert checksum == checksum
            let sampleStr = samples.mapIt($it).join(";")
            echo &"{bits},{backend},{storage},{inf},{outf},{rows},{threads},{calls},{median(samples):.6f},{sampleStr}"
  shutdown(ctx)
