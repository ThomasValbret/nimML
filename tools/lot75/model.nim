## Build this same source separately inside both release trees. Keep all
## benchmark instrumentation outside the model and its tuning policy.
import std/[json, monotimes, os, strutils, times]
import nimml/core/[tensor, dtype, alloc]
import nimml/nn/typed_transformer
import nimml/optim/typed_optimizer
import nimml/runtime/execution_context
import nimml/backend/dispatch
import nimml/parallel/pool

static:
  doAssert not defined(nimmlGemvComparison) and not defined(nimmlLot71Bench)
  doAssert not defined(nimmlLot72Bench) and not defined(nimmlLot73Bench)
  doAssert not defined(nimmlLot74Bench)

const
  d = 512
  hidden = 768
  vocab = 128
  prefix = 32
  tokens = 96
  capacity = prefix + tokens
  bytes = vocab * sizeof(float32)

proc build(seed: int; precise: bool): TypedLanguageModel[float32] =
  let dt = dtypeOf(float32)
  let pp = parameterPrecision(dt, dt, dt, dt, dt)
  var salt = seed
  proc param(key: string; shape: openArray[int]; gamma = false): TypedParameter =
    inc salt
    let x = emptyOf[float32](shape)
    for i in 0..<x.numel:
      x.basePtr[i] = float32((i*17 + salt*13) mod 97 - 48) / 512'f32
      if gamma: x.basePtr[i] += 1'f32
    newTypedParameter(key, x, pp)
  proc affine(key: string; ni, no: int): TypedAffineSpec =
    typedAffine(param(key & ".w", [ni,no]), param(key & ".b", [no]))
  proc norm(key: string): TypedNormSpec =
    typedNorm(param(key & ".gamma", [d], true), param(key & ".beta", [d]))
  var blocks: seq[TypedTransformerBlockSpec]
  for i in 0..<2:
    let p = "b" & $i
    blocks.add TypedTransformerBlockSpec(
      norm1: norm(p & ".n1"), norm2: norm(p & ".n2"),
      q: affine(p & ".q", d,d), k: affine(p & ".k", d,d div 2),
      v: affine(p & ".v", d,d div 2), outProj: affine(p & ".o", d,d),
      ffIn: affine(p & ".up", d,hidden), ffOut: affine(p & ".down", hidden,d))
  let emb = param("emb", [vocab,d])
  let cfg = typedTransformerConfig(d, 4, hidden, kvHeads = 2,
    gradientProducts = tgpAccurateResidual, accurateForwardAffine = precise,
    accurateForwardNorm = true, forwardGemv = tgvAdaptive)
  newTypedLanguageModel(cfg, capacity, emb, blocks, norm("final"),
    typedAffine(emb, param("head.b", [vocab])), float32, tieEmbeddings = true)

proc main() =
  doAssert paramCount() == 5
  let seed = parseInt(paramStr(1))
  let threads = parseInt(paramStr(2))
  let product = paramStr(3)
  let rounds = parseInt(paramStr(4))
  doAssert seed in 0..999999 and threads in [2,8]
  doAssert product in ["native","precise"] and rounds in [2,6]
  let model = build(seed, product == "precise")
  let ctx = newExecutionContext(threads = threads, backend = backendAuto,
                                memoryLimit = 192*1024*1024)
  var input: array[capacity,int]
  for i in 0..<capacity: input[i] = (i*17 + 3) mod vocab
  var prefill, decode: seq[int64]
  var reference, output: array[(tokens+1)*vocab,float32]
  var allocations: int
  withContext(ctx):
    for rep in 0..<rounds:
      let session = newTypedGenerationSession(model, capacity, pageSize = 8,
        prefillThreads = threads, decodeThreads = 2)
      let start = getMonoTime()
      let first = session.appendTypedTokens(input.toOpenArray(0,prefix-1))
      prefill.add (getMonoTime()-start).inNanoseconds
      doAssert first.numel == vocab and first.isContiguous
      copyMem(addr output[0], first.basePtr, bytes)
      resetTensorAllocationCount()
      var elapsed: int64
      for i in 0..<tokens:
        let tick = getMonoTime()
        let logits = session.appendTypedTokens([input[prefix+i]])
        elapsed += (getMonoTime()-tick).inNanoseconds
        doAssert logits.numel == vocab and logits.isContiguous
        copyMem(addr output[(i+1)*vocab], logits.basePtr, bytes)
      if rep == 0:
        reference = output
        allocations = tensorAllocationCount()
      else:
        doAssert equalMem(addr reference, addr output, sizeof(output))
        doAssert tensorAllocationCount() == allocations
      decode.add elapsed
  ctx.shutdown()
  let file = open(paramStr(5), fmWrite)
  doAssert file.writeBuffer(addr reference, sizeof(reference)) == sizeof(reference)
  file.close()
  echo $(%*{"seed":seed, "prefill_threads":threads, "decode_threads":2,
            "product":product, "prefill_ns":prefill, "decode_ns":decode,
            "allocations":allocations})

main()
