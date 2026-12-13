## Court exemple — sampling avancé (greedy, min-p, beam).
import std/strformat
import nimml

let logits = [Scalar(2.0), Scalar(1.0), Scalar(0.5), Scalar(-1.0)]
let r = newRng(42)

let greedy = sampleToken(logits, r, temperature = 0)
let nucleus = sampleToken(logits, r, samplingConfig(temperature = 0.8, topP = 0.9, minP = 0.05))
echo &"demo_sampling: greedy={greedy} nucleus={nucleus}"

proc score(tokens: openArray[int]): seq[float64] =
  ## Prefers continuing with token 1.
  result = newSeq[float64](4)
  result[1] = 3.0
  if tokens.len > 1: result[tokens[^1] mod 4] += 0.5

let beam = beamSearch([0], 3, 2, score)
echo &"demo_sampling: beam={beam}"
