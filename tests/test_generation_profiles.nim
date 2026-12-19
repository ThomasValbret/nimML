## Scoped generation budgets, packed-code parity, paged score reuse.
import std/[json, math]
import nimml
import nimml/nn/architectures/transformer/kv_paged

template rejects(body: untyped) =
  block:
    var rejected = false
    try: body
    except ValueError: rejected = true
    doAssert rejected

type ObservedHead = ref object of Layer
  delegate: Layer
  budgets: seq[int]
  fail: bool

method forward(h: ObservedHead; x: Tensor): Tensor =
  h.budgets.add(parallelCapacity())
  if h.fail: raise newException(ValueError, "test head failure")
  forward(h.delegate, x)

proc tinyLm(): LanguageModelLayer =
  var cfg = transformerConfig(32,4,64,true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  result = languageModel(64,64,2,cfg,pkNone)
  result.training = false

let budget = min(4,cpuProfileBudget())
let ctx = newExecutionContext(threads=budget,backend=backendScalar,deterministic=true)
let mismatch = newExecutionContext(threads=budget,backend=backendScalar,
  deterministic=true,memoryLimit=1024)
let pre = CpuThreadProfile(recommendedThreads: budget,isa: isaScalar,deterministic: true)
let dec = CpuThreadProfile(recommendedThreads: 1,isa: isaScalar,deterministic: true)
let profiles = generationThreadProfiles(pre,dec)
let bad = generationThreadProfiles(pre,CpuThreadProfile(recommendedThreads: 0))

withContext(ctx):
  setGlobalSeed(387)
  for bits in [32,8,4]:
    let m = tinyLm()
    if bits != 32: enableLanguageModelQuant(m,bits)
    let h = ObservedHead(delegate: if bits == 32: Layer(m.head) else: m.headQuant)
    if bits == 32: m.loraHead = h
    else: m.headQuant = h
    for policy in [defaultCachePolicy(),pagedCachePolicy(5),pagedCachePolicy(5,ring=true),
                   autoCachePolicy(pagedMinCapacity=1,pageSize=5)]:
      let cfg = samplingConfig(temperature=0.8,topK=8)
      let base = newGenerationSession(m,[1,7,3],16,cfg,policy,seed=13)
      h.budgets.setLen(0)
      let tuned = newGenerationSession(m,[1,7,3],16,cfg,policy,seed=13,profiles=profiles)
      doAssert h.budgets == @[budget]
      doAssert tuned.generationThreadBudgets == (budget,1)
      doAssert parallelCapacity() == budget and threadBudgetLimit() == 0
      let expected = base.generateN(4)
      h.budgets.setLen(0)
      var observed: seq[int]
      tuned.stream(4) do (id,index: int):
        doAssert parallelCapacity() == budget and threadBudgetLimit() == 0
        doAssert index == observed.len
        observed.add(id)
      doAssert observed == expected and tuned.tokens == base.tokens
      doAssert h.budgets == @[1,1,1,1]
      doAssert tuned.materializeCalls == 0 and tuned.kvStorageBytes == base.kvStorageBytes
      doAssert rngToJson(tuned.rng) == rngToJson(base.rng)
      let before = tuned.tokens
      let rngBefore = rngToJson(tuned.rng)
      let bytesBefore = tuned.kvStorageBytes
      rejects: tuned.setGenerationThreadProfiles(bad)
      doAssert tuned.generationThreadBudgets == (budget,1)
      withContext(mismatch):
        rejects: discard tuned.step()
        if not policy.ring:
          rejects: tuned.reset()
          rejects: tuned.truncate(3)
          rejects: discard tuned.fork()
      doAssert tuned.tokens == before and rngToJson(tuned.rng) == rngBefore
      doAssert tuned.kvStorageBytes == bytesBefore and not tuned.finished
      if not policy.ring:
        if budget > 1:
          withThreadBudget(1):
            rejects: tuned.reset()
            doAssert threadBudgetLimit() == 1
          doAssert tuned.tokens == before
        h.budgets.setLen(0)
        let f = tuned.fork()
        doAssert h.budgets == @[budget] and f.generationThreadBudgets == (budget,1)
        doAssert f.tokens == tuned.tokens and rngToJson(f.rng) == rngToJson(tuned.rng)
        doAssert f.generateN(2) == tuned.generateN(2)
        h.budgets.setLen(0)
        tuned.truncate(3)
        tuned.reset()
        doAssert h.budgets == @[budget,budget] and tuned.tokens == @[1,7,3]
      tuned.setGenerationThreadProfiles()
      doAssert tuned.generationThreadBudgets == (0,0)
      h.budgets.setLen(0)
      discard tuned.step()
      doAssert h.budgets == @[budget]
      doAssert generate(m,[1,2],4,cfg,seed=31,policy=policy,profiles=profiles) ==
        generate(m,[1,2],4,cfg,seed=31,policy=policy)
    echo "✔ bits=", bits, " session parity, scopes, lifecycle, policy rejection"
  block constructorAndException:
    let m = tinyLm()
    let h = ObservedHead(delegate: m.head)
    m.loraHead = h
    m.training = true
    let r = newRng(42)
    let saved = rngToJson(r)
    rejects: discard newGenerationSession(m,[1,2],8,samplingConfig(),rng=r,profiles=bad)
    doAssert h.budgets.len == 0 and m.training and rngToJson(r) == saved
    let s = newGenerationSession(m,[1,2],8,samplingConfig(),profiles=profiles)
    h.fail = true
    rejects: discard s.step()
    doAssert m.training and threadBudgetLimit() == 0 and parallelCapacity() == budget
    echo "✔ rejected construction and exceptional scope restoration"

  block compactSessions:
    for bits in [4,8]:
      let m = tinyLm()
      freezeForInference(m,bits)
      for policy in [defaultCachePolicy(),pagedCachePolicy(5)]:
        let cfg = samplingConfig(temperature=0)
        doAssert generate(m,[1,7,3],6,cfg,policy=policy,profiles=profiles) ==
          generate(m,[1,7,3],6,cfg,policy=policy)
    echo "✔ compact INT4/INT8 generation"

  block actualCalibration:
    let modelFactory = proc(): LanguageModelLayer = tinyLm()
    let cfg = samplingConfig(temperature=0)
    let policy = pagedCachePolicy(4)
    let factory = generationCpuProbeFactory(modelFactory,[1,2,3],12,cfg,policy)
    let pf = profileCpuThreads(factory,[1],poolThreads=budget,backend=backendScalar,
      warmup=1,repetitions=1,rounds=1)
    let df = profileCpuThreads(generationCpuProbeFactory(modelFactory,[1,2,3],
      12,cfg,policy,decodeTokens=2),[1],poolThreads=budget,backend=backendScalar,
      warmup=1,repetitions=1,rounds=1)
    let m = tinyLm()
    let tuned = newGenerationSession(m,[1,2,3],12,cfg,policy,
      profiles=generationThreadProfiles(pf,df))
    doAssert tuned.generationThreadBudgets == (1,1)
    doAssert tuned.generateN(2).len == 2 and parallelCapacity() == budget
    rejects:
      discard generationCpuProbeFactory(modelFactory,[1,2],3,cfg,decodeTokens=1)
    echo "✔ real session calibration and adoption"

  block inputMajorCodes:
    for bits in [4,8]:
      for inF in [1,3,65,129]:
        for outF in [1,2,31,32,33,65]:
          let q = quantizedLinear(seqLinear(inF,outF),bits)
          q.packedI8 = @[] # explicitly exercise legacy/code-only layout
          let x = empty([2,5,inF])
          x.randomUniformInPlace(-1,1)
          let y = forward(q,x)
          for r in 0..<10:
            for j in 0..<outF:
              var sum = 0.0
              for i in 0..<inF:
                let pos = i*outF+j
                let code = if bits == 8: int(q.codes[pos])-127
                           elif pos mod 2 == 0: int(q.codes[pos div 2] and 15)-7
                           else: int(q.codes[pos div 2] shr 4)-7
                sum += float64(x.basePtr[r*inF+i])*float64(code)
              let oracle = Scalar(sum*float64(q.scales[j])+float64(q.bias.basePtr[j]))
              doAssert abs(y.basePtr[r*outF+j]-oracle) <= 1e-6*max(1.0,abs(oracle))
    echo "✔ code-only INT4/INT8, odd widths, tails, parallel tiles"

  block pagedOracle:
    let l = attention(32,4,2,causal=true,window=17,slopes = @[0.01,0.02,0.04,0.08])
    l.training = false
    proc same(a,b: Tensor) =
      doAssert a.shape == b.shape
      for i in 0..<a.numel:
        doAssert abs(a.basePtr[i]-b.basePtr[i]) <= 1e-5
    for pageSize in [1,7,64,65]:
      let c = newPagedKVCache(l,2,67,pageSize=pageSize,ring=true)
      let oracle = newPagedKVCache(l,2,67,pageSize=pageSize,ring=true)
      let prefix = empty([2,66,32])
      prefix.randomUniformInPlace(-0.2,0.2)
      let dense = newKVCache(l,2,67,0)
      let expected = cachedPrefill(l,prefix,dense,0)
      same(cachedPrefill(l,prefix,c,0),expected)
      same(cachedPrefill(l,prefix,oracle,0),expected)
      for _ in 0..<5:
        let x = empty([2,1,32])
        x.randomUniformInPlace(-0.2,0.2)
        same(cachedStep(l,x,c,0),cachedStepMaterialized(l,x,oracle,0))
      doAssert c.materializeCalls == 0 and oracle.materializeCalls == 5
      let q = zeros([2,1,32])
      let masked = coreFromPages(l,q,c,67,0,100)
      doAssert masked.active == @[false,false]
      for i in 0..<masked.y.numel: doAssert masked.y.basePtr[i] == 0
    echo "✔ paged ring wrap, GQA/window/tails, bounded score scratch vs dense oracle"
shutdown(mismatch)
shutdown(ctx)
echo "Generation profile qualification: OK"
