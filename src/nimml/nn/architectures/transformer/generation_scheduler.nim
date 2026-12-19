## Single-owner synchronous generation admission and scheduling.
## No background threads, hidden RPC service, or automatic context changes.
## Reserve the full lifetime KV tensor payload before admitting a request.
import std/[deques, tables]
import ../../layers/sequence_common
import ./[models, generation]

type
  GenerationSchedulerConfig* = object
    kvBudgetBytes*: int       ## Strict reserved KV payload limit (positive).
    maxActive*, maxPending*, maxQueuedPromptTokens*: int
    maxBatchSize*, maxDecodeRows*, maxPrefillRequests*, maxPrefillTokens*: int
    prefillChunkSize*: int    ## 0 retains whole-prompt admission; positive opt-in
  GenerationAdmissionStatus* = enum
    gasAccepted, gasQueueFull, gasQueuedTokenLimit, gasKvBudgetExceeded,
    gasPrefillTooLong
  GenerationAdmission* = object
    status*: GenerationAdmissionStatus
    id*: uint64              ## zero for a rejected request
    reservedBytes*: int      ## full lifetime estimate, even on rejection
  GenerationEventKind* = enum
    gekAdmitted, gekToken, gekCompleted, gekFailed, gekCancelled
  GenerationStopReason* = enum
    gsrNone, gsrEos, gsrCapacity, gsrExecutionError, gsrCancelled
  GenerationEvent* = object
    id*: uint64
    kind*: GenerationEventKind
    token*: int              ## only for gekToken; otherwise -1
    generated*: int          ## total generated tokens so far for this request
    reason*: GenerationStopReason
    error*: string           ## only for gekFailed
  GenerationRequestState* = enum
    grsUnknown, grsQueued, grsActive
  GenerationRequestStatus* = object
    state*: GenerationRequestState
    generated*, reservedBytes*, allocatedBytes*: int
    prefilledTokens*, promptTokens*: int
    prefillInProgress*: bool
  GenerationSchedulerStats* = object
    active*, pending*, queuedPromptTokens*: int
    prefilling*: int          ## subset of active, not yet decoding
    kvReservedBytes*, kvAllocatedBytes*: int
    peakKvReservedBytes*, peakKvAllocatedBytes*: int
    accepted*, completed*, failed*, cancelled*: uint64
  GenerationTick* = object
    events*: seq[GenerationEvent]
    decodeRows*, prefillRequests*, prefillTokens*: int
    blockedByKvBudget*: bool
    stats*: GenerationSchedulerStats
  ScheduledRequest = ref object
    id: uint64
    request: GenerationRequest
    session: GenerationSession
    prefill: GenerationPrefill
    kind: GenerationCacheKind
    reservation, generated: int
  GenerationScheduler* = ref object
    model: LanguageModelLayer
    revision: uint64
    limits: GenerationSchedulerConfig
    pending, active, prefilling: Deque[ScheduledRequest]
    counters: GenerationSchedulerStats

proc checkLimits(c: GenerationSchedulerConfig) =
  trCheck(c.kvBudgetBytes > 0 and c.maxActive > 0 and c.maxPending > 0 and
    c.maxQueuedPromptTokens > 0 and c.maxBatchSize > 0 and c.maxDecodeRows > 0 and
    c.maxPrefillRequests > 0 and c.maxPrefillTokens > 0 and
    c.prefillChunkSize >= 0 and c.prefillChunkSize <= c.maxPrefillTokens,
    "scheduler limits must be positive; chunk size must be in 0..maxPrefillTokens")

proc generationSchedulerConfig*(kvBudgetBytes: int; maxActive = 16;
    maxPending = 128; maxQueuedPromptTokens = 65536; maxBatchSize = 8;
    maxDecodeRows = 16; maxPrefillRequests = 8; maxPrefillTokens = 4096;
    prefillChunkSize = 0):
    GenerationSchedulerConfig =
  result = GenerationSchedulerConfig(kvBudgetBytes: kvBudgetBytes,
    maxActive: maxActive,maxPending: maxPending,maxQueuedPromptTokens: maxQueuedPromptTokens,
    maxBatchSize: maxBatchSize,maxDecodeRows: maxDecodeRows,
    maxPrefillRequests: maxPrefillRequests,maxPrefillTokens: maxPrefillTokens,
    prefillChunkSize: prefillChunkSize)
  checkLimits(result)

proc newGenerationScheduler*(m: LanguageModelLayer; config: GenerationSchedulerConfig):
    GenerationScheduler =
  trCheck(m != nil,"nil scheduler model")
  checkLimits(config)
  GenerationScheduler(model: m,revision: m.revision,limits: config,
    pending: initDeque[ScheduledRequest](),active: initDeque[ScheduledRequest](),
    prefilling: initDeque[ScheduledRequest]())

proc checkModel(s: GenerationScheduler) =
  trCheck(s != nil and s.model != nil and s.model.revision == s.revision,
    "scheduler model revision changed; cancel outstanding requests and create a new scheduler")

proc config*(s: GenerationScheduler): GenerationSchedulerConfig =
  s.limits

proc stats*(s: GenerationScheduler): GenerationSchedulerStats =
  result = s.counters
  result.active = s.active.len+s.prefilling.len
  result.prefilling = s.prefilling.len
  result.pending = s.pending.len

proc requestStatus*(s: GenerationScheduler; id: uint64): GenerationRequestStatus =
  ## Snapshot, not a mutable session reference; terminal IDs are unknown.
  for job in s.pending.items:
    if job.id == id:
      return GenerationRequestStatus(state: grsQueued,reservedBytes: job.reservation,
        promptTokens: job.request.prompt.len)
  for job in s.active.items:
    if job.id == id:
      return GenerationRequestStatus(state: grsActive,generated: job.generated,
        reservedBytes: job.reservation,allocatedBytes: job.session.kvStorageBytes,
        prefilledTokens: job.session.promptLen,promptTokens: job.session.promptLen)
  for job in s.prefilling.items:
    if job.id == id:
      let progress = job.prefill.prefillProgress
      return GenerationRequestStatus(state: grsActive,reservedBytes: job.reservation,
        allocatedBytes: job.prefill.kvStorageBytes,prefillInProgress: true,
        prefilledTokens: progress.consumed,promptTokens: progress.total)

proc isIdle*(s: GenerationScheduler): bool =
  s.pending.len == 0 and s.active.len == 0 and s.prefilling.len == 0

proc jobBytes(job: ScheduledRequest): int =
  if job.prefill != nil: job.prefill.kvStorageBytes else: job.session.kvStorageBytes

proc addPayload(s: GenerationScheduler; job: ScheduledRequest; allocated: var int) =
  let bytes = job.jobBytes
  trCheck(bytes >= 0 and bytes <= job.reservation and
    bytes <= s.counters.kvReservedBytes-allocated,"scheduler KV accounting")
  allocated += bytes

proc livePayload(s: GenerationScheduler): int =
  for job in s.active.items: s.addPayload(job,result)
  for job in s.prefilling.items: s.addPayload(job,result)

proc observe(s: GenerationScheduler) =
  ## Only live, scheduler-owned cache payload. Temporary model activations,
  ## alignment, weights, host metadata and caller-owned allocations are not KV.
  let allocated = s.livePayload()
  s.counters.kvAllocatedBytes = allocated
  s.counters.peakKvAllocatedBytes = max(s.counters.peakKvAllocatedBytes,allocated)
  s.counters.peakKvReservedBytes = max(s.counters.peakKvReservedBytes,s.counters.kvReservedBytes)

proc submit*(s: GenerationScheduler; request: GenerationRequest): GenerationAdmission =
  ## Nonblocking enqueue, no model execution or KV allocation. Invalid input
  ## raises ValueError; backpressure or a permanently impossible request
  ## returns a typed status and consumes neither ID nor queue capacity.
  checkModel(s)
  trCheck(request.rng == nil,"scheduler accepts seed-only requests")
  let kind = validateGenerationRequest(s.model,request)
  let bytes =
    if kind == gckPaged: estimatePagedLanguageCacheBytes(s.model,1,request.capacity,request.policy.pageSize)
    else: estimateContiguousLanguageCacheBytes(s.model,1,request.capacity)
  result.reservedBytes = bytes
  if bytes > s.limits.kvBudgetBytes:
    result.status = gasKvBudgetExceeded
  elif (s.limits.prefillChunkSize == 0 and request.prompt.len > s.limits.maxPrefillTokens) or
      request.prompt.len > s.limits.maxQueuedPromptTokens:
    result.status = gasPrefillTooLong
  elif s.pending.len >= s.limits.maxPending:
    result.status = gasQueueFull
  elif request.prompt.len > s.limits.maxQueuedPromptTokens-s.counters.queuedPromptTokens:
    result.status = gasQueuedTokenLimit
  else:
    trCheck(s.counters.accepted < high(uint64),"scheduler request IDs exhausted")
    var stored = request
    # Caller mutation after submission cannot alter a queued prompt.
    stored.prompt = newSeq[int](request.prompt.len)
    for i,tok in request.prompt: stored.prompt[i] = tok
    inc s.counters.accepted
    result.status = gasAccepted
    result.id = s.counters.accepted
    s.pending.addLast(ScheduledRequest(id: result.id,request: stored,
      reservation: bytes,kind: kind))
    s.counters.queuedPromptTokens += stored.prompt.len

proc event(job: ScheduledRequest; kind: GenerationEventKind;
           token = -1; reason = gsrNone; error = ""): GenerationEvent =
  GenerationEvent(id: job.id,kind: kind,token: token,generated: job.generated,
                  reason: reason,error: error)

proc release(s: GenerationScheduler; job: ScheduledRequest) =
  trCheck(job.reservation <= s.counters.kvReservedBytes,"scheduler release accounting")
  s.counters.kvReservedBytes -= job.reservation
  job.session = nil
  job.prefill = nil

proc fail(s: GenerationScheduler; job: ScheduledRequest; report: var GenerationTick;
          msg: string) =
  s.release(job)
  inc s.counters.failed
  report.events.add(event(job,gekFailed,reason=gsrExecutionError,error=msg))

proc complete(s: GenerationScheduler; job: ScheduledRequest; report: var GenerationTick;
              reason: GenerationStopReason) =
  s.release(job)
  inc s.counters.completed
  report.events.add(event(job,gekCompleted,reason=reason))

proc cancel*(s: GenerationScheduler; id: uint64): bool =
  ## Cancellation is synchronous; no future token/event for this ID.
  ## Finished IDs are not kept; an unknown/terminal ID returns false.
  trCheck(s != nil,"nil scheduler")
  for i in 0..<s.pending.len:
    if s.pending[i].id == id:
      let job = s.pending[i]
      s.counters.queuedPromptTokens -= job.request.prompt.len
      # Preserve FIFO without retaining cancelled queue entries.
      var keep = initDeque[ScheduledRequest]()
      for j in 0..<s.pending.len:
        if j != i: keep.addLast(s.pending[j])
      s.pending = move(keep)
      inc s.counters.cancelled
      return true
  for i in 0..<s.active.len:
    if s.active[i].id == id:
      let job = s.active[i]
      s.release(job)
      var keep = initDeque[ScheduledRequest]()
      for j in 0..<s.active.len:
        if j != i: keep.addLast(s.active[j])
      s.active = move(keep)
      inc s.counters.cancelled
      s.observe()
      return true
  for i in 0..<s.prefilling.len:
    if s.prefilling[i].id == id:
      let job = s.prefilling[i]
      s.release(job)
      var keep = initDeque[ScheduledRequest]()
      for j in 0..<s.prefilling.len:
        if j != i: keep.addLast(s.prefilling[j])
      s.prefilling = move(keep)
      inc s.counters.cancelled
      s.observe()
      return true

proc cancelAll*(s: GenerationScheduler): seq[GenerationEvent] =
  ## Explicit bulk shutdown/cancellation; the scheduler is reusable if the
  ## model revision is unchanged. No completed output is retained.
  trCheck(s != nil,"nil scheduler")
  while s.pending.len > 0:
    let job = s.pending.popFirst()
    inc s.counters.cancelled
    result.add(event(job,gekCancelled,reason=gsrCancelled))
  s.counters.queuedPromptTokens = 0
  while s.active.len > 0:
    let job = s.active.popFirst()
    s.release(job)
    inc s.counters.cancelled
    result.add(event(job,gekCancelled,reason=gsrCancelled))
  while s.prefilling.len > 0:
    let job = s.prefilling.popFirst()
    s.release(job)
    inc s.counters.cancelled
    result.add(event(job,gekCancelled,reason=gsrCancelled))
  s.observe()

type
  BatchKey = tuple[kind: GenerationCacheKind,budget,length: int]

proc decodeRound(s: GenerationScheduler; report: var GenerationTick) =
  # Pop at most maxDecodeRows from the front. Reinsert surviving jobs at
  # the tail in the *original* selection order, regardless of computation
  # grouping. Unselected jobs are therefore served first on the next tick.
  let count = min(s.limits.maxDecodeRows,s.active.len)
  report.decodeRows = count
  var jobs = newSeq[ScheduledRequest](count)
  var groups = initOrderedTable[BatchKey,seq[int]]()
  for i in 0..<count:
    let job = s.active.popFirst()
    jobs[i] = job
    let key: BatchKey = (job.kind,job.session.generationThreadBudgets.decode,1)
    groups.mgetOrPut(key,@[]).add(i)
  for indices in groups.values:
    var start = 0
    while start < indices.len:
      let n = min(s.limits.maxBatchSize,indices.len-start)
      var sessions = newSeq[GenerationSession](n)
      var old = newSeq[int](n)
      for j in 0..<n:
        let job = jobs[indices[start+j]]
        sessions[j] = job.session
        old[j] = job.session.tokens.len
      var failure = ""
      var failed = false
      try:
        discard stepBatch(sessions,s.limits.maxBatchSize)
      except CatchableError as err:
        failed = true
        failure = err.msg
      # stepBatch may commit earlier groups before an exception. Never hide
      # a committed token: inspect the authoritative session even on failure.
      # This call is one compatible group, so failures normally commit none.
      for j in 0..<n:
        let i = indices[start+j]
        let job = jobs[i]
        let ss = sessions[j]
        if ss.tokens.len == old[j]+1:
          inc job.generated
          report.events.add(event(job,gekToken,token=ss.tokens[^1]))
        if failed:
          s.fail(job,report,failure)
        elif ss.finished:
          let reason = if ss.tokens[^1] == ss.eos: gsrEos else: gsrCapacity
          s.complete(job,report,reason)
      start += n
  for job in jobs:
    if job.session != nil: s.active.addLast(job)
  # All temporary session references disappear before admitRound allocates
  # another cache. This is important when reusing the freed reservation.
  s.observe()

proc admitRound(s: GenerationScheduler; report: var GenerationTick) =
  var jobs: seq[ScheduledRequest]
  var groups = initOrderedTable[BatchKey,seq[int]]()
  while s.pending.len > 0 and jobs.len < s.limits.maxPrefillRequests and
      jobs.len < s.limits.maxActive-s.active.len:
    let job = s.pending.peekFirst()
    if job.request.prompt.len > s.limits.maxPrefillTokens-report.prefillTokens: break
    if job.reservation > s.limits.kvBudgetBytes-s.counters.kvReservedBytes:
      report.blockedByKvBudget = true
      break
    discard s.pending.popFirst()
    s.counters.queuedPromptTokens -= job.request.prompt.len
    s.counters.kvReservedBytes += job.reservation
    s.counters.peakKvReservedBytes = max(s.counters.peakKvReservedBytes,s.counters.kvReservedBytes)
    report.prefillTokens += job.request.prompt.len
    inc report.prefillRequests
    let key: BatchKey = (job.kind,job.request.profiles.generationThreadBudgets.prefill,
                         job.request.prompt.len)
    groups.mgetOrPut(key,@[]).add(jobs.len)
    jobs.add(job)
  for indices in groups.values:
    var start = 0
    while start < indices.len:
      let n = min(s.limits.maxBatchSize,indices.len-start)
      var requests = newSeq[GenerationRequest](n)
      for j in 0..<n: requests[j] = jobs[indices[start+j]].request
      try:
        let sessions = newGenerationSessions(s.model,requests,s.limits.maxBatchSize)
        for j in 0..<n: jobs[indices[start+j]].session = sessions[j]
      except CatchableError as err:
        for j in 0..<n: s.fail(jobs[indices[start+j]],report,err.msg)
      start += n
  # Observe successful prefill allocations before releasing prompt-only rows.
  # Failed/in-flight partial allocations and model workspace are not measured
  # by this payload high-water mark; the runtime memory limit governs those.
  var live = s.counters.kvAllocatedBytes
  for job in jobs:
    if job.session != nil:
      let bytes = job.session.kvStorageBytes
      trCheck(bytes >= 0 and bytes <= job.reservation and
        bytes <= s.counters.kvReservedBytes-live,"scheduler prefill KV accounting")
      live += bytes
  s.counters.peakKvAllocatedBytes = max(s.counters.peakKvAllocatedBytes,live)
  # Admit surviving rows in FIFO order, independent of grouping. Completed
  # prompt-only requests emit admission+completion in the same tick.
  for job in jobs:
    if job.session == nil: continue
    report.events.add(event(job,gekAdmitted))
    if job.session.finished:
      s.complete(job,report,gsrCapacity)
    else:
      job.request.prompt.setLen(0) # session now owns the history
      s.active.addLast(job)
  s.observe()

proc chunkRound(s: GenerationScheduler; report: var GenerationTick) =
  ## Old prefill jobs rotate just like decode jobs. Only one append per row
  ## per tick; total prompt work and requests remain bounded. Admission is
  ## FIFO with the same full-lifetime reservation as whole-prompt admission.
  var jobs: seq[ScheduledRequest]
  var groups = initOrderedTable[BatchKey,seq[int]]()
  template selectJob(job: ScheduledRequest) =
    let progress = job.prefill.prefillProgress
    let count = min(progress.total-progress.consumed,
                    min(s.limits.prefillChunkSize,s.limits.maxPrefillTokens-report.prefillTokens))
    let key: BatchKey = (job.kind,job.request.profiles.generationThreadBudgets.prefill,count)
    groups.mgetOrPut(key,@[]).add(jobs.len)
    jobs.add(job)
    report.prefillTokens += count
    inc report.prefillRequests
  while s.prefilling.len > 0 and report.prefillRequests < s.limits.maxPrefillRequests and
      report.prefillTokens < s.limits.maxPrefillTokens:
    let job = s.prefilling.popFirst()
    selectJob(job)
  while s.pending.len > 0 and report.prefillRequests < s.limits.maxPrefillRequests and
      report.prefillTokens < s.limits.maxPrefillTokens and
      jobs.len < s.limits.maxActive-s.active.len-s.prefilling.len:
    let job = s.pending.peekFirst()
    if job.reservation > s.limits.kvBudgetBytes-s.counters.kvReservedBytes:
      report.blockedByKvBudget = true
      break
    discard s.pending.popFirst()
    s.counters.queuedPromptTokens -= job.request.prompt.len
    s.counters.kvReservedBytes += job.reservation
    s.counters.peakKvReservedBytes = max(s.counters.peakKvReservedBytes,s.counters.kvReservedBytes)
    try:
      job.prefill = beginGenerationPrefill(s.model,job.request)
    except CatchableError as err:
      s.fail(job,report,err.msg)
      inc report.prefillRequests # bound even unsuccessful admission attempts
      continue
    job.request.prompt = @[] # handle now owns its private prompt
    selectJob(job)
  for key,indices in groups.pairs:
    var start = 0
    while start < indices.len:
      let n = min(s.limits.maxBatchSize,indices.len-start)
      var handles = newSeq[GenerationPrefill](n)
      for j in 0..<n: handles[j] = jobs[indices[start+j]].prefill
      try:
        advanceGenerationPrefillBatch(handles,key.length)
      except CatchableError as err:
        for j in 0..<n: s.fail(jobs[indices[start+j]],report,err.msg)
      start += n
  var live = s.livePayload()
  for job in jobs:
    if job.prefill != nil: s.addPayload(job,live)
  s.counters.peakKvAllocatedBytes = max(s.counters.peakKvAllocatedBytes,live)
  for job in jobs:
    if job.prefill == nil: continue
    let progress = job.prefill.prefillProgress
    if progress.consumed == progress.total:
      try:
        job.session = finishGenerationPrefill(job.prefill)
      except CatchableError as err:
        s.fail(job,report,err.msg)
        continue
      job.prefill = nil
      report.events.add(event(job,gekAdmitted))
      if job.session.finished: s.complete(job,report,gsrCapacity)
      else: s.active.addLast(job)
    else:
      s.prefilling.addLast(job)
  s.observe()

proc tick*(s: GenerationScheduler): GenerationTick =
  ## Decode first (one token for each selected old active row), then admit.
  ## Never starts decode on a newly admitted row until a subsequent tick.
  ## Per-tick work is bounded by row/prompt-token limits; no wall-time SLA.
  checkModel(s)
  s.decodeRound(result)
  if s.limits.prefillChunkSize == 0: s.admitRound(result)
  else: s.chunkRound(result)
  result.stats = s.stats()
