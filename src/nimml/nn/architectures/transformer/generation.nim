## GenerationSession — decode stateful avec choix de cache KV (contig / paginé).
## `generate` public est une façade session (défaut = cache contigu, compat historique).
## RNG : la session possède ou reçoit un `Rng` ; pas de singleton ExecutionContext.
import ../../../core/[alloc, tensor, token_ids]
import ../../../data/rng
import ../../../nlp/sampling
import ../../layers/sequence_common
import ./models

export samplingConfig, SamplingConfig, sampleToken

type
  GenerationCacheKind* = enum
    gckContiguous ## défaut `generate` — même chemin qu'avant la session
    gckPaged
    gckAuto       ## capacité / budget mémoire → paged ou contig

  GenerationCachePolicy* = object
    kind*: GenerationCacheKind
    pageSize*: int           ## défaut 16
    ring*: bool              ## truncate/fork refusent ring
    pagedMinCapacity*: int   ## auto : paged si capacity >= seuil (défaut 64)
    memoryBudgetBytes*: int  ## auto : paged si empreinte contig > budget (0 = off)

  GenerationSession* = ref object
    model*: LanguageModelLayer
    policy*: GenerationCachePolicy
    cfg*: SamplingConfig
    eos*: int
    rng*: Rng
    tokens*: seq[int]
    promptLen*: int
    capacity*: int
    cacheKind*: GenerationCacheKind ## résolu ; jamais `gckAuto`
    finished*: bool
    contig: LanguageCache
    paged: PagedLanguageCache
    logits: seq[Scalar]
    stepIds: TokenIds

proc defaultCachePolicy*(): GenerationCachePolicy =
  GenerationCachePolicy(
    kind: gckContiguous, pageSize: 16, ring: false,
    pagedMinCapacity: 64, memoryBudgetBytes: 0)

proc pagedCachePolicy*(pageSize = 16; ring = false): GenerationCachePolicy =
  GenerationCachePolicy(
    kind: gckPaged, pageSize: pageSize, ring: ring,
    pagedMinCapacity: 64, memoryBudgetBytes: 0)

proc autoCachePolicy*(pagedMinCapacity = 64; memoryBudgetBytes = 0;
                      pageSize = 16; ring = false): GenerationCachePolicy =
  GenerationCachePolicy(
    kind: gckAuto, pageSize: pageSize, ring: ring,
    pagedMinCapacity: pagedMinCapacity, memoryBudgetBytes: memoryBudgetBytes)

proc resolveCacheKind*(policy: GenerationCachePolicy; capacity: int;
                       estimatedContigBytes: int): GenerationCacheKind =
  case policy.kind
  of gckContiguous, gckPaged:
    policy.kind
  of gckAuto:
    let byLen = capacity >= policy.pagedMinCapacity
    let byMem = policy.memoryBudgetBytes > 0 and
                estimatedContigBytes > policy.memoryBudgetBytes
    if byLen or byMem: gckPaged else: gckContiguous

proc lastTokenLogits(z: Tensor; vocab: int): Tensor =
  trCheck(z.shape.len == 3 and z.shape[2] == vocab and z.shape[1] >= 1,
          "logits shape")
  let bsz = z.shape[0]
  let t = z.shape[1]
  result = empty([bsz, 1, vocab])
  for b in 0..<bsz:
    for j in 0..<vocab:
      result.basePtr[b * vocab + j] = z.basePtr[(b * t + (t - 1)) * vocab + j]

proc cloneRng(r: Rng): Rng =
  ## Copie d'état PCG (compatible futur `rngToJson` / ExecutionContext).
  trCheck(r != nil, "nil rng")
  Rng(st: r.st, spareGauss: r.spareGauss, hasSpareGauss: r.hasSpareGauss)

proc vocabOf(s: GenerationSession): int {.inline.} =
  s.model.backbone.embedding.vocab

proc cacheUsed(s: GenerationSession): int {.inline.} =
  if s.cacheKind == gckPaged: s.paged.used else: s.contig.used

proc kvStorageBytes*(s: GenerationSession): int =
  if s.cacheKind == gckPaged: pagedLanguageCacheStorageBytes(s.paged)
  else: languageCacheStorageBytes(s.contig)

proc pagesAllocated*(s: GenerationSession): int =
  if s.cacheKind == gckPaged: pagesAllocated(s.paged) else: 0

proc materializeCalls*(s: GenerationSession): int =
  if s.cacheKind == gckPaged: pagedLanguageMaterializeCalls(s.paged) else: 0

proc storeLogits(s: GenerationSession; z: Tensor) =
  let v = s.vocabOf
  let last = lastTokenLogits(z, v)
  if s.logits.len != v: s.logits = newSeq[Scalar](v)
  for j in 0..<v: s.logits[j] = last.basePtr[j]

proc allocateCaches(s: GenerationSession) =
  trCheck(s.policy.pageSize > 0, "pageSize")
  case s.cacheKind
  of gckContiguous:
    s.contig = newLanguageCache(s.model, 1, s.capacity)
    s.paged = nil
  of gckPaged:
    s.paged = newPagedLanguageCache(s.model, 1, s.capacity,
                                    pageSize = s.policy.pageSize,
                                    ring = s.policy.ring)
    s.contig = nil
  of gckAuto:
    trCheck(false, "cache kind still Auto")

proc runPrefill(s: GenerationSession) =
  trCheck(s.tokens.len > 0, "empty prefill")
  trCheck(s.tokens.len <= s.capacity, "prefill exceeds capacity")
  let ids = tokenIds([1, s.tokens.len], s.tokens)
  let z =
    if s.cacheKind == gckPaged: s.model.cachedPrefill(ids, s.paged)
    else: s.model.cachedPrefill(ids, s.contig)
  s.storeLogits(z)
  s.finished = s.tokens.len >= s.capacity

proc newGenerationSession*(m: LanguageModelLayer; prompt: openArray[int];
                           capacity: int; cfg: SamplingConfig;
                           policy = defaultCachePolicy(); eos = -1;
                           seed = 42'u64; rng: Rng = nil): GenerationSession =
  ## Prefill immédiat du prompt. `rng` injecté (ex. futur `ctx.rngStream`) prime sur `seed`.
  let vocab = m.backbone.embedding.vocab
  let maxLen = m.backbone.position.maxLen
  trCheck(prompt.len > 0 and capacity >= prompt.len and capacity <= maxLen and
          eos >= -1 and eos < vocab, "session prompt/capacity/eos")
  for id in prompt: trCheck(id >= 0 and id < vocab, "prompt token")
  let est = estimateContiguousLanguageCacheBytes(m, 1, capacity)
  let kind = resolveCacheKind(policy, capacity, est)
  result = GenerationSession(
    model: m, policy: policy, cfg: cfg, eos: eos,
    rng: if rng != nil: rng else: newRng(seed),
    tokens: @prompt, promptLen: prompt.len, capacity: capacity,
    cacheKind: kind, finished: false,
    stepIds: tokenIds([1, 1], [0]))
  result.allocateCaches()
  let prev = m.training
  m.training = false
  try:
    result.runPrefill()
  finally:
    m.training = prev

proc step*(s: GenerationSession): int =
  ## Tire un token ; `-1` si déjà terminé. Après un tirage non-eos avec de la place,
  ## avance le KV pour laisser la session prête au pas suivant.
  if s.finished: return -1
  let v = s.vocabOf
  trCheck(s.logits.len == v, "session logits missing")
  let prev = s.model.training
  s.model.training = false
  try:
    result = sampleToken(s.logits, s.rng, s.cfg, s.tokens)
    s.tokens.add(result)
    if result == s.eos or s.tokens.len >= s.capacity:
      s.finished = true
    else:
      s.stepIds.data[0] = TokenId(result)
      let z =
        if s.cacheKind == gckPaged: s.model.cachedStep(s.stepIds, s.paged)
        else: s.model.cachedStep(s.stepIds, s.contig)
      s.storeLogits(z)
  finally:
    s.model.training = prev

proc generateN*(s: GenerationSession; maxNew: int): seq[int] =
  ## Génère jusqu'à `maxNew` nouveaux tokens (sans le prompt).
  trCheck(maxNew >= 0, "maxNew")
  let start = s.tokens.len
  for _ in 0..<maxNew:
    if s.finished: break
    discard s.step()
  if s.tokens.len > start: s.tokens[start .. ^1]
  else: @[]

proc stream*(s: GenerationSession; maxNew: int;
             onToken: proc(token: int; index: int)) =
  ## Callback par token généré (`index` 0-based dans cet appel).
  trCheck(maxNew >= 0, "maxNew")
  var i = 0
  while i < maxNew and not s.finished:
    let id = s.step()
    if id < 0: break
    onToken(id, i)
    inc i

proc reset*(s: GenerationSession; keepPrompt = true) =
  ## Vide le KV ; re-prefill le prompt si `keepPrompt`, sinon session sans tokens.
  if s.cacheKind == gckPaged:
    trCheck(not s.policy.ring, "reset paged ring: use a fresh session")
  let prev = s.model.training
  s.model.training = false
  try:
    if s.cacheKind == gckPaged:
      reset(s.paged, s.model.revision)
    else:
      reset(s.contig, s.model.revision)
    if keepPrompt:
      trCheck(s.promptLen > 0, "promptLen")
      if s.tokens.len < s.promptLen:
        trCheck(false, "tokens shorter than promptLen")
      s.tokens.setLen(s.promptLen)
      s.runPrefill()
    else:
      s.tokens.setLen(0)
      s.promptLen = 0
      s.logits.setLen(0)
      s.finished = true
  finally:
    s.model.training = prev

proc truncate*(s: GenerationSession; len: int) =
  ## Garde le préfixe `tokens[0..<len]`, reconstruit le KV par re-prefill (simple/correct).
  trCheck(len >= 1 and len <= s.tokens.len, "truncate len")
  if s.cacheKind == gckPaged:
    trCheck(not s.policy.ring, "truncate paged ring unsupported")
  s.tokens.setLen(len)
  s.promptLen = min(s.promptLen, len)
  let prev = s.model.training
  s.model.training = false
  try:
    if s.cacheKind == gckPaged:
      reset(s.paged, s.model.revision)
    else:
      reset(s.contig, s.model.revision)
    s.runPrefill()
  finally:
    s.model.training = prev

proc fork*(s: GenerationSession): GenerationSession =
  ## Nouvelle session au même préfixe (re-prefill) + RNG cloné.
  trCheck(s.tokens.len > 0, "fork empty session")
  if s.cacheKind == gckPaged:
    trCheck(not s.policy.ring, "fork paged ring unsupported")
  let promptLen = s.promptLen
  result = newGenerationSession(
    s.model, s.tokens, s.capacity, s.cfg, s.policy, s.eos,
    rng = cloneRng(s.rng))
  result.promptLen = promptLen
  result.finished = s.finished

proc generate*(m: LanguageModelLayer; prompt: openArray[int]; maxNew: int;
               cfg: SamplingConfig; eos = -1; seed = 42'u64;
               policy = defaultCachePolicy()): seq[int] =
  ## Prefill + decode. Défaut `policy` = cache contigu (sorties identiques à l'historique).
  let vocab = m.backbone.embedding.vocab
  let maxLen = m.backbone.position.maxLen
  trCheck(prompt.len > 0 and maxNew >= 0 and prompt.len <= maxLen and
          maxNew <= maxLen - prompt.len and eos >= -1 and eos < vocab,
          "generation length/eos")
  for id in prompt: trCheck(id >= 0 and id < vocab, "prompt token")
  if maxNew == 0: return @prompt
  let s = newGenerationSession(
    m, prompt, prompt.len + maxNew, cfg, policy, eos, seed = seed)
  discard s.generateN(maxNew)
  s.tokens

proc generate*(m: LanguageModelLayer; prompt: openArray[int]; maxNew: int;
               eos = -1; temperature = 1.0; topK = 0; topP = 1.0;
               seed = 42'u64; policy = defaultCachePolicy()): seq[int] =
  ## Surcharge compat — délègue à `nlp/sampling`.
  generate(m, prompt, maxNew,
           samplingConfig(temperature = temperature, topK = topK, topP = topP),
           eos = eos, seed = seed, policy = policy)
