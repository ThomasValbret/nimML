## Qualification: advanced sampling (temp, top-k/p, min-p, penalties, beam).
import std/math
import nimml

block greedy_temp0:
  let r = newRng(1)
  let logits = [Scalar(0.1), Scalar(2.0), Scalar(0.5)]
  doAssert sampleToken(logits, r, temperature = 0) == 1
  doAssert sampleToken(logits, r, samplingConfig(temperature = 0)) == 1

block topk_restricts:
  # Token 0 dominates after top-k=1 even if others have mass under soft temp.
  let r = newRng(7)
  let logits = [Scalar(3.0), Scalar(2.9), Scalar(2.8)]
  for i in 0..<20:
    doAssert sampleToken(logits, r, temperature = 1.0, topK = 1) == 0

block topp_nucleus:
  # With topP tiny, only the best logit survives the nucleus.
  let r = newRng(3)
  let logits = [Scalar(5.0), Scalar(0.0), Scalar(-1.0)]
  for i in 0..<10:
    doAssert sampleToken(logits, r, temperature = 1.0, topP = 0.1) == 0

block minp_filters_tail:
  # Softmax ≈ [0.576, 0.212, 0.212]; minP=0.5 keeps only the max (0.576 ≥ 0.5·0.576).
  let r = newRng(11)
  let logits = [Scalar(1.0), Scalar(0.0), Scalar(0.0)]
  let cfg = samplingConfig(temperature = 1.0, minP = 0.5)
  for i in 0..<15:
    doAssert sampleToken(logits, r, cfg) == 0

block repetition_penalty_shifts:
  var values = [1.0, 2.0, 0.5]
  applyPenalties(values, [1], repetitionPenalty = 2.0)
  # Seen token 1 was positive → divided by 2 → 1.0; token 0 stays 1.0 → ties prefer lower id in sort,
  # but raw values: token0=1, token1=1 after penalty.
  doAssert abs(values[1] - 1.0) < 1e-12
  doAssert values[0] == 1.0
  let r = newRng(99)
  # Strong penalty on the natural argmax (token 1) should favor token 0 under greedy.
  let logits = [Scalar(1.0), Scalar(1.5), Scalar(0.0)]
  let cfg = samplingConfig(temperature = 0, repetitionPenalty = 10.0)
  doAssert sampleToken(logits, r, cfg, prevTokens = [1]) == 0

block frequency_presence:
  var values = [0.0, 3.0, 3.0]
  applyPenalties(values, [1, 1, 2], frequencyPenalty = 1.0, presencePenalty = 0.5)
  # token1: 3 - 1*2 - 0.5 = 0.5; token2: 3 - 1*1 - 0.5 = 1.5
  doAssert abs(values[1] - 0.5) < 1e-12
  doAssert abs(values[2] - 1.5) < 1e-12

block beam_picks_best_path:
  # Deterministic scorer: prefer token 1 then 0.
  proc score(tokens: openArray[int]): seq[float64] =
    if tokens.len == 1:
      @[0.0, 5.0, -10.0]
    else:
      @[4.0, 0.0, -10.0]
  let decoded = beamSearch([0], 2, 2, score)
  doAssert decoded == @[0, 1, 0]

block beam_step_width:
  let hyps = @[
    BeamHypothesis(tokens: @[0], logProb: 0.0),
    BeamHypothesis(tokens: @[1], logProb: -0.1)]
  let rows = @[@[1.0, 0.0], @[0.0, 2.0]]
  let nxt = beamSearchStep(hyps, rows, 2)
  doAssert nxt.len == 2
  doAssert nxt[0].tokens.len == 2

block generate_with_config:
  let cfgT = transformerConfig(4, 2, 8, true)
  let m = languageModel(16, 8, 1, cfgT)
  m.training = false
  let sc = samplingConfig(temperature = 0, repetitionPenalty = 1.2)
  let gen = generate(m, [1, 2], 2, sc)
  doAssert gen.len == 4
  doAssert gen[0] == 1 and gen[1] == 2

echo "Sampling qualification: all tests passed"
