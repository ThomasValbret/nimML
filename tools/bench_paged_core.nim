## Isolated paged-attention core: width,page,query length,threads,median milliseconds.
## Run with one optional thread-count argument; compare the same command on main.
import std/[monotimes,times,algorithm,strformat,os,strutils]
import nimml
import nimml/nn/architectures/transformer/kv_paged
let n = if paramCount()>0: parseInt(paramStr(1)) else: 1
let ctx = newExecutionContext(threads=n,backend=backendScalar)
withContext(ctx):
  setGlobalSeed(42)
  for width in [128,256]:
    for page in [16,64,65]:
      let l = attention(width,4,2,causal=true)
      l.training=false
      let cache = newPagedKVCache(l,1,512,pageSize=page)
      let x = empty([1,512,width])
      x.randomUniformInPlace(-0.2,0.2)
      discard cachedPrefill(l,x,cache,0)
      for tq in [1,128]:
        let q = empty([1,tq,width])
        q.randomUniformInPlace(-0.2,0.2)
        var samples: seq[float64]
        for i in 0..<13:
          let start = getMonoTime()
          let outp = coreFromPages(l,q,cache,512,512-tq,0)
          doAssert outp.active[0]
          if i>1: samples.add(float64(inNanoseconds(getMonoTime()-start))/1e6)
        samples.sort()
        echo &"{width},{page},{tq},{n},{samples[samples.len div 2]:.6f}"
shutdown(ctx)
