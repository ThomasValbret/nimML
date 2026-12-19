## GenerationSession — decode stateful avec choix de cache KV (contig / paginé).
## `generate` public est une façade session (défaut = cache contigu, compat historique).
## RNG : la session possède ou reçoit un `Rng` ; pas de singleton ExecutionContext.
import std/[sets, tables]
import ../../../core/[alloc, tensor, token_ids]
import ../../../data/rng
import ../../../runtime/cpu_profile
import ../../../parallel/pool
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

  GenerationThreadProfiles* = object
    ## Optional, immutable-by-interface pair of calibrated runtime policies.
    ## A default value leaves the caller's existing thread policy unchanged.
    enabled: bool
    prefill, decode: CpuThreadProfile

  GenerationRequest* = object
    ## A request for independent session creation; use generationRequest().
    prompt*: seq[int]
    capacity*: int
    cfg*: SamplingConfig
    policy*: GenerationCachePolicy
    eos*: int
    seed*: uint64
    rng*: Rng
    profiles*: GenerationThreadProfiles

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
    threadProfiles: GenerationThreadProfiles

proc generationThreadProfiles*(prefill, decode: CpuThreadProfile): GenerationThreadProfiles =
  ## Copy only adoption metadata; timing samples are not session state.
  proc compact(p: CpuThreadProfile): CpuThreadProfile =
    CpuThreadProfile(recommendedThreads: p.recommendedThreads, isa: p.isa,
      deterministic: p.deterministic, memoryLimit: p.memoryLimit)
  GenerationThreadProfiles(enabled: true, prefill: compact(prefill), decode: compact(decode))

proc checkProfiles(p: GenerationThreadProfiles) =
  if p.enabled:
    checkCpuProfile(p.prefill)
    checkCpuProfile(p.decode)

proc setGenerationThreadProfiles*(s: GenerationSession;
                                  profiles = GenerationThreadProfiles()) =
  ## Validate both before replacing policy. Default clears it without touching KV/RNG.
  checkProfiles(profiles)
  s.threadProfiles = profiles

proc generationThreadBudgets*(profiles: GenerationThreadProfiles): tuple[prefill, decode: int] =
  ## (0, 0) means no session-specific caps.
  if profiles.enabled:
    (profiles.prefill.recommendedThreads, profiles.decode.recommendedThreads)
  else: (0, 0)

proc generationThreadBudgets*(s: GenerationSession): tuple[prefill, decode: int] =
  generationThreadBudgets(s.threadProfiles)

template withGenerationBudget(s: GenerationSession; phase: untyped; body: untyped) =
  ## The public entry point validates before any session mutation.
  if s.threadProfiles.enabled:
    withThreadBudget(s.threadProfiles.phase.recommendedThreads):
      body
  else:
    body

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

proc checkedLogits(z: Tensor; batch, vocab: int): Tensor =
  trCheck(z != nil and z.shape.len == 3 and z.shape[0] == batch and
          z.shape[1] >= 1 and z.shape[2] == vocab,"logits shape")
  z.contiguous

proc copyLastLogits(s: GenerationSession; z: Tensor; row: int) =
  # z has been checked and made contiguous once for the full batch.
  let v = s.vocabOf
  let base = (row*z.shape[1]+z.shape[1]-1)*v
  if s.logits.len != v: s.logits = newSeq[Scalar](v)
  for j in 0..<v: s.logits[j] = z.basePtr[base+j]

proc storeLogits(s: GenerationSession; z: Tensor) =
  s.copyLastLogits(checkedLogits(z,1,s.vocabOf),0)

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
  withGenerationBudget(s, prefill):
    let z =
      if s.cacheKind == gckPaged: s.model.cachedPrefill(ids, s.paged)
      else: s.model.cachedPrefill(ids, s.contig)
    s.storeLogits(z)
  s.finished = s.tokens.len >= s.capacity

proc prepareGenerationSession(m: LanguageModelLayer; prompt: openArray[int];
                           capacity: int; cfg: SamplingConfig;
                           policy = defaultCachePolicy(); eos = -1;
                           seed = 42'u64; rng: Rng = nil;
                           profiles = GenerationThreadProfiles()): GenerationSession =
  trCheck(m != nil, "nil generation model")
  let vocab = m.backbone.embedding.vocab
  let maxLen = m.backbone.position.maxLen
  trCheck(prompt.len > 0 and capacity >= prompt.len and capacity <= maxLen and
          eos >= -1 and eos < vocab, "session prompt/capacity/eos")
  for id in prompt: trCheck(id >= 0 and id < vocab, "prompt token")
  checkProfiles(profiles)
  let est = estimateContiguousLanguageCacheBytes(m, 1, capacity)
  let kind = resolveCacheKind(policy, capacity, est)
  result = GenerationSession(
    model: m, policy: policy, cfg: cfg, eos: eos,
    rng: if rng != nil: rng else: newRng(seed),
    tokens: @prompt, promptLen: prompt.len, capacity: capacity,
    cacheKind: kind, finished: false,
    stepIds: tokenIds([1, 1], [0]), threadProfiles: profiles)
  result.allocateCaches()

proc newGenerationSession*(m: LanguageModelLayer; prompt: openArray[int];
                           capacity: int; cfg: SamplingConfig;
                           policy = defaultCachePolicy(); eos = -1;
                           seed = 42'u64; rng: Rng = nil;
                           profiles = GenerationThreadProfiles()): GenerationSession =
  ## Prefill immédiat du prompt. `rng` injecté prime sur `seed`.
  result = prepareGenerationSession(m,prompt,capacity,cfg,policy,eos,seed,rng,profiles)
  let prev = m.training
  m.training = false
  try:
    result.runPrefill()
  finally:
    m.training = prev

proc generationRequest*(prompt: openArray[int]; capacity: int;
                        cfg = samplingConfig(); policy = defaultCachePolicy();
                        eos = -1; seed = 42'u64; rng: Rng = nil;
                        profiles = GenerationThreadProfiles()): GenerationRequest =
  GenerationRequest(prompt: @prompt,capacity: capacity,cfg: cfg,policy: policy,
    eos: eos,seed: seed,rng: rng,profiles: profiles)

proc validateGenerationRequest*(m: LanguageModelLayer; r: GenerationRequest):
    GenerationCacheKind =
  ## Allocation-free validation for admission controllers. Match the ordinary
  ## session's resolved cache and check sampler/profile metadata up front.
  trCheck(m != nil and r.prompt.len > 0 and r.capacity >= r.prompt.len and
    r.capacity <= m.backbone.position.maxLen and r.eos >= -1 and
    r.eos < m.backbone.embedding.vocab and r.policy.pageSize > 0,
    "generation request dimensions/eos")
  for id in r.prompt:
    trCheck(id >= 0 and id < m.backbone.embedding.vocab, "prompt token")
  discard samplingConfig(r.cfg.temperature,r.cfg.topK,r.cfg.topP,r.cfg.minP,
    r.cfg.repetitionPenalty,r.cfg.frequencyPenalty,r.cfg.presencePenalty,r.cfg.typicalP)
  checkProfiles(r.profiles)
  let est = estimateContiguousLanguageCacheBytes(m,1,r.capacity)
  result = resolveCacheKind(r.policy,r.capacity,est)
  if result == gckPaged:
    trCheck(r.policy.pageSize <= r.capacity,"pageSize larger than capacity")

proc estimateGenerationKVBytes*(m: LanguageModelLayer; r: GenerationRequest): int =
  ## Full-lifetime KV payload reservation, conservatively including even the
  ## final slot which may not be written when generation stops on EOS/capacity.
  let kind = validateGenerationRequest(m,r)
  if kind == gckPaged:
    estimatePagedLanguageCacheBytes(m,1,r.capacity,r.policy.pageSize)
  else:
    estimateContiguousLanguageCacheBytes(m,1,r.capacity)

const DefaultGenerationBatchSize* = 8

type GenerationBatchKey = tuple[model: pointer, kind: GenerationCacheKind, budget, count: int]

proc phaseBudget(s: GenerationSession; prefill: bool): int {.inline.} =
  if not s.threadProfiles.enabled: 0
  elif prefill: s.threadProfiles.prefill.recommendedThreads
  else: s.threadProfiles.decode.recommendedThreads

proc appendGroups(sessions: openArray[GenerationSession]; indices: openArray[int];
                  prefill: bool): seq[seq[int]] =
  ## Equal append length, model identity, cache kind and thread cap only.
  ## Different KV capacities, positions, page sizes, ring policies, sampling
  ## configs and RNGs *do not* prevent compatible projections from batching.
  var groups = initOrderedTable[GenerationBatchKey,seq[int]]()
  for i in indices:
    let s = sessions[i]
    let key: GenerationBatchKey = (cast[pointer](s.model),s.cacheKind,phaseBudget(s,prefill),
                                   if prefill: s.tokens.len else: 1)
    groups.mgetOrPut(key,@[]).add(i)
  for group in groups.values: result.add(group)

iterator microbatches(groups: seq[seq[int]]; limit: int): seq[int] =
  for group in groups:
    var start = 0
    while start < group.len:
      let count = min(limit,group.len-start)
      yield group[start..<start+count]
      start += count

proc invalidate(s: GenerationSession) =
  if s.cacheKind == gckPaged: invalidateLanguageCache(s.paged)
  else: invalidateLanguageCache(s.contig)

proc batchForward(sessions: openArray[GenerationSession]; indices: openArray[int];
                  ids: TokenIds; prefill: bool): Tensor =
  ## The grouping preflight has guaranteed one model/kind/cap per call.
  let s0 = sessions[indices[0]]
  let m = s0.model
  let budget = phaseBudget(s0,prefill)
  let prev = m.training
  m.training = false
  try:
    template compute(body: untyped) =
      if budget > 0:
        withThreadBudget(budget): body
      else: body
    case s0.cacheKind
    of gckPaged:
      var caches = newSeq[PagedLanguageCache](indices.len)
      for j,i in indices: caches[j] = sessions[i].paged
      compute:
        result = m.cachedAppendBatch(ids,caches)
    of gckContiguous:
      var caches = newSeq[LanguageCache](indices.len)
      for j,i in indices: caches[j] = sessions[i].contig
      compute:
        result = m.cachedAppendBatch(ids,caches)
    of gckAuto: trCheck(false, "unresolved session cache")
  finally:
    m.training = prev

proc newGenerationSessions*(m: LanguageModelLayer; requests: openArray[GenerationRequest];
                            maxBatchSize = DefaultGenerationBatchSize): seq[GenerationSession] =
  ## Batched construction: group equal prompt lengths and compatible phase caps.
  ## Ragged lengths are separate groups, never padded. All state is per session.
  trCheck(maxBatchSize > 0,"generation batch size")
  var rngs = initHashSet[pointer]()
  for r in requests:
    if r.rng != nil:
      let id = cast[pointer](r.rng)
      trCheck(id notin rngs,"shared RNG in batch requests")
      rngs.incl(id)
  var indices = newSeq[int](requests.len)
  for i,r in requests:
    result.add(prepareGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,r.eos,
                                       r.seed,r.rng,r.profiles))
    indices[i] = i
  for group in microbatches(appendGroups(result,indices,true),maxBatchSize):
    let t = result[group[0]].tokens.len
    var rows = newSeq[seq[int]](group.len)
    for j,i in group: rows[j] = result[i].tokens
    let ids = tokenIdsBatched(rows)
    let z = checkedLogits(batchForward(result,group,ids,true),group.len,result[group[0]].vocabOf)
    trCheck(z.shape[1] == t,"batched prefill logits length")
    for j,i in group:
      result[i].copyLastLogits(z,j)
      result[i].finished = result[i].tokens.len >= result[i].capacity

type GenerationPrefill* = ref object
  ## Incomplete prompt state is deliberately NOT a GenerationSession.
  ## The session is only exposed when the entire prompt has been processed.
  session: GenerationSession
  consumed,total: int
  failed: bool

proc beginGenerationPrefill*(m: LanguageModelLayer; r: GenerationRequest): GenerationPrefill =
  ## Allocate independent cache state, but do not execute any prompt tokens.
  ## Seed-only ownership is required; no mutable external RNG alias.
  trCheck(r.rng == nil,"chunked prefill accepts seed-only requests")
  discard validateGenerationRequest(m,r)
  let session = prepareGenerationSession(m,r.prompt,r.capacity,r.cfg,r.policy,r.eos,
    r.seed,nil,r.profiles)
  GenerationPrefill(session: session,total: r.prompt.len)

proc prefillProgress*(h: GenerationPrefill): tuple[consumed,total: int] =
  trCheck(h != nil,"nil generation prefill")
  (h.consumed,h.total)

proc kvStorageBytes*(h: GenerationPrefill): int =
  trCheck(h != nil and h.session != nil,"closed generation prefill")
  h.session.kvStorageBytes

proc advanceGenerationPrefillBatch*(handles: openArray[GenerationPrefill]; count: int) =
  ## Uniform append length across one compatible microbatch; previous prompt
  ## offsets may differ. No padding or RNG draws. Validate all handles before
  ## writing; a catchable failure poisons the entire group and cannot be retried.
  trCheck(handles.len > 0 and count > 0,"chunked prefill batch/count")
  var seen = initHashSet[pointer]()
  var sessions = newSeq[GenerationSession](handles.len)
  var indices = newSeq[int](handles.len)
  var rows = newSeq[seq[int]](handles.len)
  for i,h in handles:
    trCheck(h != nil and h.session != nil and not h.failed and
      count <= h.total-h.consumed,"invalid/complete chunked prefill")
    let id = cast[pointer](h)
    trCheck(id notin seen,"duplicate chunked prefill")
    seen.incl(id)
    let ss = h.session
    trCheck(ss.cacheUsed == h.consumed,"chunked prefill cursor mismatch")
    checkProfiles(ss.threadProfiles)
    if i > 0:
      trCheck(ss.model == sessions[0].model and ss.cacheKind == sessions[0].cacheKind and
        phaseBudget(ss,true) == phaseBudget(sessions[0],true),"incompatible chunked prefill batch")
    case ss.cacheKind
    of gckPaged: validateBatchAppend(ss.model,ss.paged,count)
    of gckContiguous: validateBatchAppend(ss.model,ss.contig,count)
    of gckAuto: trCheck(false,"unresolved chunked prefill cache")
    sessions[i] = ss
    indices[i] = i
    rows[i] = ss.tokens[h.consumed..<h.consumed+count]
  let ids = tokenIdsBatched(rows)
  try:
    let z = checkedLogits(batchForward(sessions,indices,ids,true),handles.len,sessions[0].vocabOf)
    trCheck(z.shape[1] == count,"chunked prefill logits length")
    # Only the last prompt token is needed for sampling. No intermediate
    # logits are retained in a handle.
    for i,h in handles:
      if h.consumed+count == h.total: sessions[i].copyLastLogits(z,i)
  except CatchableError:
    for h in handles:
      h.failed = true
      h.session.invalidate()
    raise
  for h in handles:
    h.consumed += count
    if h.consumed == h.total:
      h.session.finished = h.session.tokens.len >= h.session.capacity

proc finishGenerationPrefill*(h: GenerationPrefill): GenerationSession =
  ## Transfer the ready session exactly once. No new computation or cache copy.
  trCheck(h != nil and h.session != nil and not h.failed and h.consumed == h.total,
    "chunked prefill not ready or already taken")
  let ss = h.session
  let ready = if ss.cacheKind == gckPaged: languageCacheReady(ss.model,ss.paged)
              else: languageCacheReady(ss.model,ss.contig)
  trCheck(ready and ss.cacheUsed == h.total,"stale chunked prefill")
  result = ss
  h.session = nil

proc checkActiveSession(s: GenerationSession; full: bool) =
  ## Also prevents single-session retry against a cache poisoned by batching.
  trCheck(s.model != nil and s.rng != nil and s.tokens.len > 0 and
    s.tokens.len < s.capacity and s.logits.len == s.vocabOf,"invalid active generation session")
  case s.cacheKind
  of gckContiguous:
    trCheck(languageCacheReady(s.model,s.contig) and s.contig.used == s.tokens.len,
            "stale/invalid contiguous session cache")
    if full: validateBatchAppend(s.model,s.contig,1)
  of gckPaged:
    trCheck(languageCacheReady(s.model,s.paged) and s.paged.used == s.tokens.len,
            "stale/invalid paged session cache")
    if full: validateBatchAppend(s.model,s.paged,1)
  of gckAuto: trCheck(false,"unresolved session cache")
  if s.threadProfiles.enabled: checkCpuProfile(s.threadProfiles.decode)

proc step*(s: GenerationSession): int =
  ## Tire un token ; `-1` si déjà terminé. Après un tirage non-eos avec de la place,
  ## avance le KV pour laisser la session prête au pas suivant.
  if s.finished: return -1
  checkActiveSession(s,false)
  let prev = s.model.training
  s.model.training = false
  try:
    result = sampleToken(s.logits, s.rng, s.cfg, s.tokens)
    s.tokens.add(result)
    if result == s.eos or s.tokens.len >= s.capacity:
      s.finished = true
    else:
      s.stepIds.data[0] = TokenId(result)
      withGenerationBudget(s, decode):
        let z =
          if s.cacheKind == gckPaged: s.model.cachedStep(s.stepIds, s.paged)
          else: s.model.cachedStep(s.stepIds, s.contig)
        s.storeLogits(z)
  finally:
    s.model.training = prev

type BatchDraw = object
  token: int
  terminal: bool
  rng: Rng

proc validateSessionList(sessions: openArray[GenerationSession]) =
  var instances = initHashSet[pointer]()
  var rngs = initHashSet[pointer]()
  for s in sessions:
    trCheck(s != nil,"nil generation session")
    let id = cast[pointer](s)
    trCheck(id notin instances,"duplicate generation session")
    instances.incl(id)
    # Even a finished session may be reset/reused later. An active session
    # sharing its RNG would mutate that finished session's state.
    if s.rng != nil:
      let rid = cast[pointer](s.rng)
      trCheck(rid notin rngs,"shared RNG in batch sessions")
      rngs.incl(rid)

proc commitDraw(s: GenerationSession; draw: BatchDraw) =
  # Keep the actual user-injected RNG object: only its PCG state is committed.
  s.tokens.add(draw.token)
  s.rng.st = draw.rng.st
  s.rng.spareGauss = draw.rng.spareGauss
  s.rng.hasSpareGauss = draw.rng.hasSpareGauss
  s.finished = draw.terminal

proc stepBatch*(sessions: openArray[GenerationSession];
                maxBatchSize = DefaultGenerationBatchSize): seq[int] =
  ## Synchronous continuous batching: one token per unfinished session,
  ## output order == input order, -1 for previously finished sessions.
  ## Preflight and sampling (using private RNG copies) cover ALL active rows
  ## before the first cache write. An execution error poisons the affected
  ## microbatch but leaves its tokens/RNG unchanged; prior successful groups
  ## remain committed, later groups untouched. Reset/truncate to recover.
  trCheck(maxBatchSize > 0,"generation batch size")
  validateSessionList(sessions)
  result = newSeq[int](sessions.len)
  for i,s in sessions:
    result[i] = -1
    if not s.finished: checkActiveSession(s,true)
  var draws = newSeq[BatchDraw](sessions.len)
  var advance = newSeq[int]()
  var terminal = newSeq[int]()
  for i,s in sessions:
    if s.finished: continue
    let rng = cloneRng(s.rng)
    let token = sampleToken(s.logits,rng,s.cfg,s.tokens)
    let done = token == s.eos or s.tokens.len+1 >= s.capacity
    draws[i] = BatchDraw(token: token,rng: rng,terminal: done)
    if done: terminal.add(i)
    else: advance.add(i)
  for group in microbatches(appendGroups(sessions,advance,false),maxBatchSize):
    var flat = newSeq[int](group.len)
    for j,i in group: flat[j] = draws[i].token
    let ids = tokenIds([group.len,1],flat)
    # Keep user-visible state intact until the whole model append succeeds.
    try:
      let z = checkedLogits(batchForward(sessions,group,ids,false),group.len,
                            sessions[group[0]].vocabOf)
      trCheck(z.shape[1] == 1,"batched decode logits length")
      for j,i in group: sessions[i].copyLastLogits(z,j)
    except CatchableError:
      for i in group: sessions[i].invalidate()
      raise
    for i in group:
      sessions[i].commitDraw(draws[i])
      result[i] = draws[i].token
  # Terminal tokens are not appended to KV, as in the single-session API.
  for i in terminal:
    sessions[i].commitDraw(draws[i])
    result[i] = draws[i].token

proc generateBatchN*(sessions: openArray[GenerationSession]; maxNew: int;
                     maxBatchSize = DefaultGenerationBatchSize): seq[seq[int]] =
  ## Each row returns only newly generated tokens, no padding.
  trCheck(maxNew >= 0 and maxBatchSize > 0,"generation batch limits")
  validateSessionList(sessions)
  result = newSeq[seq[int]](sessions.len)
  for _ in 0..<maxNew:
    let ids = stepBatch(sessions,maxBatchSize)
    var work = false
    for i,id in ids:
      if id >= 0:
        result[i].add(id)
        work = true
    if not work: break

proc streamBatch*(sessions: openArray[GenerationSession]; maxNew: int;
                  onToken: proc(sessionIndex,token,index: int);
                  maxBatchSize = DefaultGenerationBatchSize) =
  ## Callbacks run in input order after each round, outside model/thread scopes.
  ## index counts newly emitted tokens for that session in this call.
  trCheck(maxNew >= 0 and maxBatchSize > 0 and onToken != nil,"generation stream limits")
  validateSessionList(sessions)
  var counts = newSeq[int](sessions.len)
  for _ in 0..<maxNew:
    let ids = stepBatch(sessions,maxBatchSize)
    var work = false
    for i,id in ids:
      if id >= 0:
        work = true
        onToken(i,id,counts[i])
        inc counts[i]
    if not work: break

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
  if keepPrompt and s.threadProfiles.enabled: checkCpuProfile(s.threadProfiles.prefill)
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
  if s.threadProfiles.enabled: checkCpuProfile(s.threadProfiles.prefill)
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
    rng = cloneRng(s.rng), profiles = s.threadProfiles)
  result.promptLen = promptLen
  result.finished = s.finished

proc generate*(m: LanguageModelLayer; prompt: openArray[int]; maxNew: int;
               cfg: SamplingConfig; eos = -1; seed = 42'u64;
               policy = defaultCachePolicy(); profiles = GenerationThreadProfiles()): seq[int] =
  ## Prefill + decode. Défaut `policy` = cache contigu (sorties identiques à l'historique).
  let vocab = m.backbone.embedding.vocab
  let maxLen = m.backbone.position.maxLen
  trCheck(prompt.len > 0 and maxNew >= 0 and prompt.len <= maxLen and
          maxNew <= maxLen - prompt.len and eos >= -1 and eos < vocab,
          "generation length/eos")
  for id in prompt: trCheck(id >= 0 and id < vocab, "prompt token")
  if maxNew == 0: return @prompt
  let s = newGenerationSession(
    m, prompt, prompt.len + maxNew, cfg, policy, eos, seed = seed, profiles = profiles)
  discard s.generateN(maxNew)
  s.tokens

proc generate*(m: LanguageModelLayer; prompt: openArray[int]; maxNew: int;
               eos = -1; temperature = 1.0; topK = 0; topP = 1.0;
               seed = 42'u64; policy = defaultCachePolicy(); profiles = GenerationThreadProfiles()): seq[int] =
  ## Surcharge compat — délègue à `nlp/sampling`.
  generate(m, prompt, maxNew,
           samplingConfig(temperature = temperature, topK = topK, topP = topP),
           eos = eos, seed = seed, policy = policy, profiles = profiles)

proc generationCpuProbeFactory*(newModel: proc(): LanguageModelLayer {.closure.};
                                prompt: openArray[int]; capacity: int;
                                cfg: SamplingConfig; policy = defaultCachePolicy();
                                decodeTokens = 0; seed = 42'u64): CpuProbeFactory =
  ## Calibrate the actual public session, not a stand-in GEMM.
  ## decodeTokens=0 times session construction (cache allocation + prefill).
  ## Positive decodeTokens times sampling + cached steps after an untimed prefix.
  ## Each call to newModel must build a PRIVATE model (including weights/state).
  ## No EOS stop and leave space for the final cached step in every trial.
  if newModel == nil or prompt.len == 0 or capacity < prompt.len or
      decodeTokens < 0 or (decodeTokens > 0 and decodeTokens >= capacity-prompt.len):
    raise newException(ValueError, "generation probe: invalid model factory, prompt or decode length")
  let prefix = @prompt
  result = proc(): CpuProbe =
    let model = newModel()
    var session: GenerationSession
    if decodeTokens == 0:
      result.run = proc() =
        session = newGenerationSession(model,prefix,capacity,cfg,policy,seed=seed)
    else:
      result.prepare = proc() =
        session = newGenerationSession(model,prefix,capacity,cfg,policy,seed=seed)
      result.run = proc() = discard session.generateN(decodeTokens)
    result.check = proc() =
      trCheck(session.tokens.len == prefix.len+decodeTokens and session.materializeCalls == 0,
              "generation probe: incomplete generation")
      session = nil

proc generationBatchCpuProbeFactory*(newModel: proc(): LanguageModelLayer {.closure.};
    requests: openArray[GenerationRequest]; maxBatchSize = DefaultGenerationBatchSize;
    decodeTokens = 0): CpuProbeFactory =
  ## Calibrate the actual batched path under the trial context's candidate cap.
  ## Use private model factories and request seeds, never live RNGs or adopted
  ## profiles. Decode timing includes sampling/packing and actual cached steps.
  ## Each request must leave space for the final timed cached step.
  trCheck(newModel != nil and requests.len > 0 and maxBatchSize > 0 and decodeTokens >= 0,
          "generation batch probe options")
  var privateRequests = newSeq[GenerationRequest](requests.len)
  for i,r in requests:
    trCheck(r.prompt.len > 0 and r.capacity >= r.prompt.len and r.rng == nil and
      not r.profiles.enabled and r.eos == -1 and
      (decodeTokens == 0 or decodeTokens < r.capacity-r.prompt.len),
      "batch probe requires seed-only, unprofiled, non-EOS requests with room")
    privateRequests[i] = r
  result = proc(): CpuProbe =
    let model = newModel()
    var sessions: seq[GenerationSession]
    if decodeTokens == 0:
      result.run = proc() =
        sessions = newGenerationSessions(model,privateRequests,maxBatchSize)
    else:
      result.prepare = proc() =
        sessions = newGenerationSessions(model,privateRequests,maxBatchSize)
      result.run = proc() = discard generateBatchN(sessions,decodeTokens,maxBatchSize)
    result.check = proc() =
      trCheck(sessions.len == privateRequests.len,"batch probe incomplete")
      for i,s in sessions:
        trCheck(s.tokens.len == privateRequests[i].prompt.len+decodeTokens and
                s.materializeCalls == 0,"batch probe incomplete generation")
      sessions.setLen(0)
