## Language-model evaluation: token NLL, perplexity, fixed-seed batch loop.
import std/math
import ../core/tensor
import ../data/rng
import ../nn/architectures/transformer/models
import ../nn/layers/sequence_common

type LmEvalResult* = object
  loss*: float64       ## mean token NLL (nats)
  perplexity*: float64 ## exp(loss)
  accuracy*: float64   ## argmax token accuracy
  tokens*: int         ## counted (non-ignored) tokens
  batches*: int

proc perplexity*(meanNll: float64): float64 =
  trCheck(meanNll > -Inf and meanNll < Inf, "non-finite NLL")
  exp(meanNll)

proc evaluateLanguageModel*(m: LanguageModelLayer, tokens: Tensor,
                            ignoreId = -100): LmEvalResult =
  ## One shifted causal LM batch; leaves `m.training` unchanged.
  trCheck(m != nil, "language model")
  let prev = m.training
  m.training = false
  try:
    let batch = shiftTokens(tokens, m.backbone.embedding.padId, ignoreId)
    let logits = m.forwardMasked(batch.input, batch.lengths)
    let loss = maskedTokenLoss(logits, batch.labels, ignoreId)
    result.loss = loss.loss
    result.perplexity = perplexity(loss.loss)
    result.accuracy = float64(loss.correct) / float64(loss.count)
    result.tokens = loss.count
    result.batches = 1
  finally:
    m.training = prev

proc evaluateLanguageBatches*(m: LanguageModelLayer, batches: openArray[Tensor],
                              ignoreId = -100, seed = 0'u64): LmEvalResult =
  ## Aggregate NLL / perplexity over fixed batches (order preserved).
  ## `seed` reseeds the global RNG for reproducible dropout-off eval setups.
  trCheck(m != nil and batches.len > 0, "eval batches")
  if seed != 0: setGlobalSeed(seed)
  let prev = m.training
  m.training = false
  var sumLoss = 0.0
  var correct = 0
  var tokens = 0
  try:
    for tokensBatch in batches:
      let batch = shiftTokens(tokensBatch, m.backbone.embedding.padId, ignoreId)
      let logits = m.forwardMasked(batch.input, batch.lengths)
      let loss = maskedTokenLoss(logits, batch.labels, ignoreId)
      sumLoss += loss.loss * float64(loss.count)
      correct += loss.correct
      tokens += loss.count
      inc result.batches
  finally:
    m.training = prev
  trCheck(tokens > 0, "all eval tokens ignored")
  result.loss = sumLoss / float64(tokens)
  result.perplexity = perplexity(result.loss)
  result.accuracy = float64(correct) / float64(tokens)
  result.tokens = tokens

proc lmEvalLoop*(m: LanguageModelLayer, batches: openArray[Tensor],
                 ignoreId = -100, seed = 42'u64): LmEvalResult =
  ## Named eval entry point: fixed seed + multi-batch perplexity suite.
  evaluateLanguageBatches(m, batches, ignoreId, seed)
