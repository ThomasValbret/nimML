## Court exemple : weight tying, LoRA sur la tête LM, perplexité.
import std/[strformat, os]
import nimml

setGlobalSeed(42)

# --- Weight tying ---
let cfg = transformerConfig(8, 2, 16, true)
let tied = languageModel(12, 16, 1, cfg, tieEmbeddings = true)
echo &"LM tied={tied.tiedEmbeddings}  headParams={tied.head.params.len}  total={tied.params.len}"

# --- LoRA + eval on an untied head (merge-safe) ---
let m = languageModel(12, 16, 1, cfg, tieEmbeddings = false)
let lora = attachLoraHead(m, rank = 2, alpha = 4.0'f32)
echo &"LoRA rank={lora.rank}  scale={lora.scale}"

var tokens = empty([1, 8])
for i in 0..<8: tokens.basePtr[i] = Scalar((i mod 5) + 1)

let opt = adamw(lr = 0.02'f32, wd = 0.0'f32)
let before = evaluateLanguageModel(m, tokens)
for i in 0..<40: discard trainLanguageBatch(m, opt, tokens)
let after = lmEvalLoop(m, [tokens], seed = 1)
echo &"ppl {before.perplexity:.3f} → {after.perplexity:.3f}  (tokens={after.tokens})"

let path = getTempDir() / "demo_lm_lora.safetensors"
saveLora(lora, path)
mergeLora(lora)
echo &"adapters sauvegardés puis fusionnés → {path}"
let merged = evaluateLanguageModel(m, tokens)
echo &"ppl après merge={merged.perplexity:.3f}"
removeFile(path)
