## Lot 82: isolated FP32 CPU benchmark worker, same raw inputs as Python.
## CLI: bench_cpu_external CASE_DIR OUTPUT_DIR THREADS
import std/[json, os, strutils, monotimes, times]
import nimml

proc loadTensor(dir, name: string; shape: openArray[int]): Tensor =
  result = empty(shape)
  let raw = readFile(dir / (name & ".f32"))
  doAssert raw.len == result.numel * sizeof(Scalar)
  if raw.len > 0: copyMem(result.basePtr, unsafeAddr raw[0], raw.len)

proc buildBenchmarkLm(dir: string; width, heads, groups, hidden, vocab,
                      depth, capacity: int): TypedLanguageModel[float32] =
  let dt = dtypeOf(float32)
  let precision = parameterPrecision(dt,dt,dt,dt,dt)
  proc loadOwner(key: string; shape: openArray[int]): TypedParameter =
    newTypedParameter(key,loadTensor(dir,key,shape),precision)
  proc norm(key: string): TypedNormSpec =
    typedNorm(loadOwner(key & ".gamma",[width]),
              loadOwner(key & ".beta",[width]))
  proc affine(key: string; ni,no: int): TypedAffineSpec =
    typedAffine(loadOwner(key,[ni,no]))
  let kv = groups*(width div heads)
  var blocks: seq[TypedTransformerBlockSpec]
  for i in 0..<depth:
    let prefix = "b" & $i
    blocks.add(TypedTransformerBlockSpec(
      norm1:norm(prefix & ".n1"), norm2:norm(prefix & ".n2"),
      q:affine(prefix & ".q",width,width), k:affine(prefix & ".k",width,kv),
      v:affine(prefix & ".v",width,kv), outProj:affine(prefix & ".o",width,width),
      ffIn:affine(prefix & ".up",width,hidden),
      ffOut:affine(prefix & ".down",hidden,width)))
  let emb = loadOwner("emb",[vocab,width])
  let config = typedTransformerConfig(width,heads,hidden,kvHeads=groups,
                                      activation=tfaRelu)
  newTypedLanguageModel(config,capacity,emb,blocks,norm("final"),
                        typedAffine(nil),float32,tieEmbeddings=true)

proc writeTensor(f: File; t: Tensor) =
  let c = t.contiguous
  let bytes = c.numel * sizeof(Scalar)
  doAssert f.writeBuffer(c.basePtr, bytes) == bytes

proc peakRssKiB(): int =
  for line in lines("/proc/self/status"):
    if line.startsWith("VmHWM:"):
      return parseInt(line.splitWhitespace()[1])
  raise newException(IOError, "VmHWM unavailable")

proc cpuAffinity(): seq[int] =
  for line in lines("/proc/self/status"):
    if line.startsWith("Cpus_allowed_list:"):
      for item in line.splitWhitespace()[1].split(','):
        let bounds = item.split('-')
        let first = parseInt(bounds[0])
        let last = if bounds.len == 1: first else: parseInt(bounds[1])
        for cpu in first..last: result.add(cpu)
      return
  raise newException(IOError, "CPU affinity unavailable")

proc run(dir, output: string; threads: int) =
  let cfg = parseFile(dir / "case.json")
  let task = cfg["task"].getStr()
  var dims: seq[int]
  for d in cfg["dims"]: dims.add(d.getInt())
  let warmup = cfg["warmup"].getInt()
  let repeats = cfg["repeats"].getInt()
  let ctx = newExecutionContext(threads = threads, backend = backendAuto,
                                deterministic = true, seed = 42)
  var samples: seq[int64]
  var outputs: seq[Tensor]
  var losses: seq[float32]
  var tensorAllocs, cnnAllocs: seq[int]
  var kvAllocated, kvReserved: int
  var isa: string
  try:
    withContext(ctx):
      case task
      of "gemm":
        let (m,k,n) = (dims[0],dims[1],dims[2])
        let a = loadTensor(dir,"a",[m,k])
        let b = loadTensor(dir,"b",[k,n])
        let c = zeros([m,n])
        for i in 0..<warmup+repeats:
          let start = getMonoTime()
          matmul(c,a,b)
          let ns = (getMonoTime()-start).inNanoseconds
          if i >= warmup: samples.add(ns)
        outputs.add(c)
      of "knn":
        let (nt,nq,d,k) = (dims[0],dims[1],dims[2],dims[3])
        let x = loadTensor(dir,"x",[nt,d])
        let y = loadTensor(dir,"y",[nt,1])
        let q = loadTensor(dir,"q",[nq,d])
        let model = fitKNN(x,y,k)
        var prediction: Tensor
        for i in 0..<warmup+repeats:
          let start = getMonoTime()
          prediction = knnPredict(model,q,false)
          let ns = (getMonoTime()-start).inNanoseconds
          if i >= warmup: samples.add(ns)
        outputs.add(prediction)
      of "mlp":
        let (batch,ni,nh,no) = (dims[0],dims[1],dims[2],dims[3])
        let x = loadTensor(dir,"x",[batch,ni])
        let y = loadTensor(dir,"y",[batch,no])
        let model = sequential(dense(ni,nh), activationLayer("tanh"), dense(nh,no))
        let params = model.params
        doAssert params.len == 4
        for i,p in params:
          p.copyInto(loadTensor(dir,"p" & $i,p.shape))
        let opt = sgd(lr = 0.01'f32)
        let loss = lossMSE()
        configure(model,opt,loss,diffMode = dmManual,prepareOptimizations = true)
        for i in 0..<warmup+repeats:
          resetBufferAllocCount()
          let start = getMonoTime()
          let value = trainStep(model,x,y,loss,opt,dmManual,0.0'f32)
          let ns = (getMonoTime()-start).inNanoseconds
          if i >= warmup:
            samples.add(ns)
            tensorAllocs.add(bufferAllocCount())
          losses.add(value)
        doAssert opt.t == warmup+repeats
        # Same flattened layout as the independent oracle and Torch worker:
        # complete loss trajectory, final parameters, final prediction.
        let trajectory = empty([losses.len])
        for i,v in losses: trajectory.basePtr[i] = v
        outputs.add(trajectory)
        outputs.add(model.params)
        outputs.add(predict(model,x))
      of "cnn":
        let (batch,ci,hidden,co,h,w) = (dims[0],dims[1],dims[2],dims[3],dims[4],dims[5])
        let x = loadTensor(dir,"x",[batch,ci,h,w])
        let y = loadTensor(dir,"y",[batch,co,h,w])
        let model = sequential(conv2d(ci,hidden,3,3,pH=1,pW=1,kernel=ckAuto),
                               activationLayer("tanh"),
                               conv2d(hidden,co,3,3,pH=1,pW=1,kernel=ckAuto))
        let params = model.params
        doAssert params.len == 4
        for i,p in params:
          p.copyInto(loadTensor(dir,"p" & $i,p.shape))
        let opt = sgd(lr=0.01'f32)
        let loss = lossMSE()
        configure(model,opt,loss,diffMode=dmManual,prepareOptimizations=true)
        for i in 0..<warmup+repeats:
          resetBufferAllocCount()
          let start = getMonoTime()
          let value = trainStep(model,x,y,loss,opt,dmManual,0.0'f32)
          let ns = (getMonoTime()-start).inNanoseconds
          if i >= warmup:
            samples.add(ns)
            cnnAllocs.add(bufferAllocCount())
          losses.add(value)
        doAssert opt.t == warmup+repeats
        let trajectory = empty([losses.len])
        for i,v in losses: trajectory.basePtr[i] = v
        outputs.add(trajectory)
        outputs.add(model.params)
        outputs.add(predict(model,x))
      of "lm-prefill", "lm-decode":
        let promptLen = dims[0]
        let steps = dims[1]
        let capacity = promptLen+steps
        let model = buildBenchmarkLm(dir,dims[2],dims[3],dims[4],dims[5],
                                     dims[6],dims[7],capacity)
        let input = loadTensor(dir,"ids",[capacity])
        var ids = newSeq[int](capacity)
        for i in 0..<capacity:
          let token = input.basePtr[i]
          doAssert token >= 0 and token < Scalar(dims[6])
          ids[i] = int(token)
          doAssert Scalar(ids[i]) == token
        let prompt = ids[0..<promptLen]
        for i in 0..<warmup+repeats:
          var session: TypedGenerationSession[float32]
          var observed: seq[Tensor]
          if task == "lm-decode":
            session = newTypedGenerationSession(model,capacity,pageSize=16)
            discard session.appendTypedTokens(prompt)
          let start = getMonoTime()
          if task == "lm-prefill":
            session = newTypedGenerationSession(model,capacity,pageSize=16)
            observed.add(session.appendTypedTokens(prompt))
          else:
            for j in 0..<steps:
              observed.add(session.appendTypedTokens([ids[promptLen+j]]))
          let ns = (getMonoTime()-start).inNanoseconds
          let stats = session.sessionStats
          doAssert stats.tokens == (if task == "lm-prefill": promptLen else: capacity)
          kvAllocated = stats.allocatedBytes
          kvReserved = stats.reservedBytes
          if i >= warmup:
            samples.add(ns)
            outputs.add(observed)
      else:
        raise newException(ValueError,"unknown task: " & task)
      isa = cpuIsaName(activeIsa())
      let peak = peakRssKiB()
      let f = open(output / "values.f32",fmWrite)
      try:
        for t in outputs: writeTensor(f,t)
      finally:
        close(f)
      writeFile(output / "measurement.json",$(%*{
        "backend":"nimml", "version":NimVersion, "threads":threads,
        "isa":isa, "samples_ns":samples, "peak_rss_kib":peak,
        "affinity":cpuAffinity(), "mlp_f32_buffer_allocs":tensorAllocs,
        "cnn_f32_buffer_allocs":cnnAllocs,
        "kv_allocated_bytes":kvAllocated,"kv_reserved_bytes":kvReserved,
        "kv_layout":(if task in ["lm-prefill","lm-decode"]: "paged" else: "")
      }))
  finally:
    shutdown(ctx)

doAssert paramCount() == 3
run(paramStr(1),paramStr(2),parseInt(paramStr(3)))
