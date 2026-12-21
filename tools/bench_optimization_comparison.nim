## Paired performance comparisons with output checks outside the timed interval.
import std/[algorithm, json, monotimes, os, strformat, strutils, times]
import nimml

type
  Sample[T] = object
    value: T
    payloadBytes: int64  # case-specific storage, not peak resident memory
  Trial[T] = proc(): Sample[T]
  Verify[T] = proc(reference, candidate: T): float64

proc median(samples: seq[float64]): float64 =
  let sorted = samples.sorted()
  let mid = sorted.len div 2
  if sorted.len mod 2 == 0: (sorted[mid-1] + sorted[mid]) / 2
  else: sorted[mid]

proc compare[T](name, baseline, optimized: string; details: JsonNode;
                reps: int; trials: array[2, Trial[T]]; verify: Verify[T]) =
  let expected = trials[0]()
  let candidate = trials[1]()
  discard verify(expected.value, candidate.value)
  # Warm both paths before timing. Each repetition runs both in alternating order.
  for trial in trials: discard trial()
  var times: array[2, seq[float64]]
  var maxError = 0.0
  for rep in 0..<reps:
    for position in 0..<2:
      let variant = (rep + position) mod 2
      let start = getMonoTime()
      let observed = trials[variant]()
      let elapsed = inNanoseconds(getMonoTime() - start)
      times[variant].add(float64(elapsed) / 1e6)
      maxError = max(maxError, verify(expected.value, observed.value))
      doAssert observed.payloadBytes ==
        (if variant == 0: expected.payloadBytes else: candidate.payloadBytes)
  let baselineMs = median(times[0])
  let optimizedMs = median(times[1])
  doAssert baselineMs > 0 and optimizedMs > 0
  echo $(%*{
    "case": name, "baseline": baseline, "optimized": optimized,
    "details": details, "baseline_ms": baselineMs, "optimized_ms": optimizedMs,
    "speedup": baselineMs / optimizedMs, "baseline_samples_ms": times[0],
    "optimized_samples_ms": times[1], "max_abs_error": maxError,
    "baseline_payload_bytes": expected.payloadBytes,
    "optimized_payload_bytes": candidate.payloadBytes
  })

proc tensorError(reference, candidate: Tensor): float64 =
  doAssert reference.shape == candidate.shape
  for i in 0..<reference.numel:
    let expected = float64(reference.basePtr[i])
    let actual = float64(candidate.basePtr[i])
    doAssert abs(expected - actual) <= 3e-5 * (1 + abs(expected)),
      &"tensor mismatch at {i}: expected {expected}, got {actual}"
    result = max(result, abs(expected - actual))

proc patterned(shape: openArray[int]; stride: int): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar((i * stride + i div 11) mod 127 - 63) / 64

proc gemm(reps: int; scalar, autoOne, autoMany: ExecutionContext) =
  # Non-multiple sizes exercise GEMM tails and multiple K panels.
  let a = patterned([257, 513], 13)
  let b = patterned([513, 319], 29)
  proc trial(ctx: ExecutionContext): Trial[Tensor] =
    result = proc(): Sample[Tensor] =
      withContext(ctx):
        result.value = empty([257, 319])
        matmul(result.value, a, b)
        result.payloadBytes = int64(result.value.numel * sizeof(Scalar))
  let details = %*{"m": 257, "k": 513, "n": 319, "payload": "output"}
  if scalar.isa != autoOne.isa:
    compare("gemm_dispatch", $scalar.isa, $autoOne.isa, details, reps,
      [trial(scalar), trial(autoOne)], tensorError)
  else:
    echo $(%*{"skip": "gemm_dispatch", "reason": "automatic dispatch resolved to scalar"})
  if autoMany.threads > 1:
    details["optimized_threads"] = %autoMany.threads
    compare("gemm_threads", "1 thread", $autoMany.threads & " threads", details, reps,
      [trial(autoOne), trial(autoMany)], tensorError)
  else:
    echo $(%*{"skip": "gemm_threads", "reason": "CPU budget is one thread"})

proc sparseOnline(reps: int; ctx: ExecutionContext) =
  withContext(ctx):
    let y = patterned([512], 19)
    let w = full([512], 1)
    for row in countup(0, 511, 5): w.basePtr[row] = 0
    for density in [1, 20]:
      let x = zeros([512, 1024])
      let rng = newRng(1519)
      for i in 0..<x.numel:
        if int(rng.nextU32() mod 100) < density:
          x.basePtr[i] = Scalar(int(rng.nextU32() mod 16) + 1) / 16
      let csr = toCSR(x)
      let initial = newWeightedOnlineRegressor(1024, learningRate=0.1, l2=0.05)
      doAssert csr.nnz > 0 and csr.storageBytes < int64(x.numel * sizeof(Scalar))
      proc trial(sparse: bool): Trial[WeightedOnlineLinear] =
        result = proc(): Sample[WeightedOnlineLinear] =
          result.value = initial
          if sparse:
            result.value.partialFitOnline(csr, y, w)
            result.payloadBytes = csr.storageBytes
          else:
            result.value.partialFitOnline(x, y, w)
            result.payloadBytes = int64(x.numel * sizeof(Scalar))
      proc verify(a, b: WeightedOnlineLinear): float64 =
        doAssert encodeClassicModel(a) == encodeClassicModel(b),
          "dense/CSR update state differs"
        doAssert b.onlineUpdates == 1 and b.onlineSampleCount == 409
        tensorError(a.onlinePredict(x), b.onlinePredict(csr))
      compare("weighted_online_" & $density & "pct", "dense", "csr",
        %*{"rows": 512, "features": 1024, "nnz": csr.nnz, "payload": "features"},
        reps, [trial(false), trial(true)], verify)

proc quantization(reps: int; ctx: ExecutionContext) =
  withContext(ctx):
    let x = patterned([16, 512], 31)
    let dense = seqLinear(512, 768)
    let weights = patterned([512, 768], 23)
    for i in 0..<weights.numel: dense.params[0].basePtr[i] = weights.basePtr[i]
    let quant = quantizedLinear(dense, 8)
    let packed = quantLinearFromPacked(512, 768, 8, quant.packedI8, @[],
      quant.scales, quant.bias)
    let denseBytes = int64((dense.params[0].numel + dense.params[1].numel) * sizeof(Scalar))
    doAssert packed.quantizedStorageBytes < denseBytes
    let baseline: Trial[Tensor] = proc(): Sample[Tensor] =
      Sample[Tensor](value: forward(dense, x), payloadBytes: denseBytes)
    let optimized: Trial[Tensor] = proc(): Sample[Tensor] =
      Sample[Tensor](value: forward(packed, x), payloadBytes: packed.quantizedStorageBytes)
    proc verify(a, b: Tensor): float64 =
      # Nearest-integer quantization error <= half a scale per weight,
      # plus floating-point accumulation allowance for this input range.
      doAssert a.shape == b.shape and a.numel == 16 * 768
      for row in 0..<16:
        var l1 = 0.0
        for col in 0..<512: l1 += abs(float64(x.basePtr[row * 512 + col]))
        for col in 0..<768:
          let i = row * 768 + col
          let error = abs(float64(a.basePtr[i]) - float64(b.basePtr[i]))
          doAssert error <= 0.501 * float64(quant.scales[col]) * l1 + 1e-4
          result = max(result, error)
    compare("linear_projection", "fp32", "packed_int8",
      %*{"rows": 16, "in": 512, "out": 768, "payload": "weights and bias"},
      reps, [baseline, optimized], verify)

proc generation(reps: int; ctx: ExecutionContext) =
  withContext(ctx):
    setGlobalSeed(1519)
    var cfg = transformerConfig(64, 4, 192, true)
    cfg.kvHeads = 2
    let model = languageModel(256, 256, 2, cfg, pkNone)
    model.training = false
    let sampling = samplingConfig(temperature=0)
    var prompts: seq[seq[int]]
    for request in 0..<4:
      var tokens: seq[int]
      for i in 0..<24: tokens.add((i * 17 + request * 31 + 1) mod 256)
      prompts.add(tokens)
    proc trial(batched: bool; policy: GenerationCachePolicy): Trial[seq[seq[int]]] =
      result = proc(): Sample[seq[seq[int]]] =
        var sessions: seq[GenerationSession]
        if batched:
          var requests: seq[GenerationRequest]
          for i, prompt in prompts:
            requests.add(generationRequest(prompt, 256, sampling, policy, seed=uint64(i+1)))
          sessions = newGenerationSessions(model, requests, maxBatchSize=4)
        else:
          for i, prompt in prompts:
            sessions.add(newGenerationSession(model, prompt, 256, sampling, policy, seed=uint64(i+1)))
        for _ in 0..<12:
          if batched: discard stepBatch(sessions, maxBatchSize=4)
          else:
            for session in sessions: discard session.step()
        for session in sessions:
          doAssert session.tokens.len == 36
          doAssert session.materializeCalls == 0
          result.value.add(session.tokens)
          result.payloadBytes += int64(session.kvStorageBytes)
    proc verify(a, b: seq[seq[int]]): float64 =
      doAssert a == b and a.len == 4, "greedy generation tokens differ"
      0.0
    let paged = trial(false, pagedCachePolicy(16))
    let contiguous = trial(false, defaultCachePolicy())
    let details = %*{"sessions": 4, "prompt_tokens": 24, "decode_tokens": 12,
      "capacity_per_session": 256, "payload": "KV cache"}
    doAssert paged().payloadBytes < contiguous().payloadBytes
    compare("generation_cache", "contiguous", "paged", details,
      reps, [contiguous, paged], verify)
    compare("generation_batching", "serial_paged", "batched_paged", details,
      reps, [paged, trial(true, pagedCachePolicy(16))], verify)

proc main() =
  let reps = if paramCount() == 0: 7 else: parseInt(paramStr(1))
  doAssert paramCount() <= 1 and reps in 3..101, "usage: comparison [repetitions: 3..101]"
  let cap = min(4, cpuProfileBudget())
  let scalar = newExecutionContext(threads=1, backend=backendScalar, deterministic=true)
  let autoOne = newExecutionContext(threads=1, backend=backendAuto, deterministic=true)
  let autoMany = newExecutionContext(threads=cap, backend=backendAuto, deterministic=true)
  defer:
    shutdown(autoMany)
    shutdown(autoOne)
    shutdown(scalar)
  echo $(%*{"format": 1, "commit": getEnv("NIMML_BENCH_COMMIT"),
    "nim": NimVersion, "arch": hostCPU, "os": hostOS,
    "isa_auto": $autoOne.isa, "repetitions": reps, "threads": cap,
    "default_threads_per_case": 1})
  gemm(reps, scalar, autoOne, autoMany)
  sparseOnline(reps, autoOne)
  quantization(reps, autoOne)
  generation(reps, autoOne)

main()
