# Dynamic CPU generation scheduler

The scheduler is an **opt-in, single-owner, synchronous** admission/round
controller over `GenerationSession`. The caller decides when to submit,
cancel and tick. No networking, background request thread, automatic
profiling, weight changes, preemption or global runtime policy changes.
The model's existing internal CPU worker pool still executes kernels.
It does not change `generate`, `stepBatch` or existing session usage.

## Example

```nim
import nimml

# Model construction/loading omitted. Use one fixed evaluation model.
let context = newExecutionContext(threads = 4, memoryLimit = 256*1024*1024)
let scheduler = newGenerationScheduler(model,
  generationSchedulerConfig(kvBudgetBytes = 64*1024*1024,
    maxActive = 8, maxPending = 64, maxQueuedPromptTokens = 16384,
    maxBatchSize = 4, maxDecodeRows = 8,
    maxPrefillRequests = 4, maxPrefillTokens = 2048,
    prefillChunkSize = 128)) # optional: 0 retains whole-prompt admission
withContext(context):
  let a = scheduler.submit(generationRequest([1, 2, 3], 128,
    samplingConfig(temperature = 0.8, topK = 40),
    pagedCachePolicy(pageSize = 16), seed = 7))
  let b = scheduler.submit(generationRequest([2, 3], 96,
    samplingConfig(temperature = 0), seed = 8))
  for admission in [a, b]:
    if admission.status != gasAccepted:
      echo "not queued: ", admission.status
  while not scheduler.isIdle:
    let round = scheduler.tick()
    for e in round.events:
      case e.kind
      of gekToken: echo e.id, ": ", e.token
      of gekCompleted: echo e.id, " finished: ", e.reason
      of gekFailed: echo e.id, " failed: ", e.error
      else: discard
    echo round.stats.kvAllocatedBytes, " / ",
         round.stats.kvReservedBytes, " KV payload bytes"
    # New arrivals or cancellations can be handled here, between ticks.
shutdown(context)
```

The example budgets are illustrative; leave room for the model, temporary
activations, logits, allocator overhead and any other runtime allocations.
Constructing the model outside the execution context, as above, means its
weights are not counted by that context. Use the same execution context
throughout a normal service run. An execution context is not whole-process
RSS accounting.

## Admission and fairness

- `submit` validates the request and its resolved cache policy, sampler and
  adopted CPU profiles without executing the model or allocating KV. It
  copies the prompt, accepts seed-only requests (no external RNG aliases),
  and returns a monotonically increasing, scheduler-local ID on acceptance.
  Invalid input raises `ValueError`. No ID is consumed on rejection.
- `gasQueueFull` and `gasQueuedTokenLimit` are temporary backpressure.
  `gasKvBudgetExceeded` and `gasPrefillTooLong` mean the request cannot
  fit the configured limits (including the individual prompt-token queue
  limit); change its capacity or limits, not just retry unchanged.
- `tick` first decodes at most `maxDecodeRows` old active rows (one token
  each), then admits at most `maxPrefillRequests` and
  `maxPrefillTokens` total prompt tokens, up to `maxActive`. New rows
  start decoding on a later tick. No padding. The default
  `prefillChunkSize = 0` keeps whole-prompt admission exactly as before.
- Set `0 < prefillChunkSize <= maxPrefillTokens` to opt into resumable
  prefill. A prompt longer than the per-tick token budget is then accepted
  if its full capacity and queued prompt fit the configured limits. Each
  selected request advances at most one chunk per tick, with a shorter
  final chunk or remaining per-tick budget. Existing partial prompts rotate
  before new FIFO admissions; decode runs first. The same per-tick request,
  token, active-slot and memory limits apply. Partial prompts occupy active
  slots and reserve their **full** lifetime KV budget as soon as started.
  No token is sampled from an incomplete prompt. `gekAdmitted` still means
  the session is ready for decode (not merely that a reservation exists).
  `report.prefillRequests` counts slice attempts in chunk mode;
  `report.prefillTokens` counts scheduled prompt tokens.
- Selected survivors move to the back of the active queue in their
  original selection order. With continued ticks, every finite active
  population receives round-robin service. The waiting queue is strict
  FIFO: an earlier request blocked by the remaining KV budget cannot be
  bypassed by a smaller later request. This prevents admission starvation
  but can leave useful capacity idle (head-of-line blocking).
- Actual computation groups by cache kind and compatible CPU phase cap;
  prefill also groups equal prompt or chunk lengths. `maxBatchSize` bounds model
  execution rows. Events carry request IDs; inter-request event order
  may reflect computation groups rather than selection order.
- Use `requestStatus(id)` for a read-only queued/active snapshot; for a
  queued row, reservedBytes is its prospective requirement, not currently
  charged. In chunk mode, an in-progress request is `grsActive` with
  `prefillInProgress = true`; `prefilledTokens` and `promptTokens`
  expose its progress. A ready active session reports its complete prompt
  length. Completed/failed/cancelled IDs are not retained; the caller
  collects tokens and terminal events. `cancel(id)` returns true exactly
  when a live request was removed; it releases its reservation immediately
  (including for partial prompts) and produces no later events. `cancelAll()` returns cancellation events.

## Memory contract

`kvBudgetBytes` **strictly limits the sum of full-lifetime KV tensor
payload reservations for admitted rows**, not process RSS or total
application memory. Contiguous cache reservation counts every capacity
slot. Paged reservation rounds capacity up to whole pages, including the
last page's unused tail. Each actual attention block's K/V width is
counted, with overflow-checked arithmetic. Reservation includes the final
slot even if stopping on EOS/capacity means it is never appended.

This is purposely more conservative than incremental allocation. It
prevents an admitted sequence from running out of the scheduler's own
KV quota halfway through decode, and avoids eviction/recomputation.
Paged allocation remains lazy: observed allocated bytes often lie below
reserved bytes and released pages may immediately free quota for another
request. The admission controller does not overcommit the difference.
Page accounting is constant time per layer; K/V page allocation publishes
the pair only after both buffers are acquired.

`stats` reports pending prompt tokens, active/pending counts, counters of
accepted/completed/failed/cancelled requests, current and peak reservations,
with `prefilling` a subset of `active`,
and observed allocated KV payload (after completed scheduler phases,
and after successful prefill before releasing prompt-only rows).
The measured allocated peak is **not** a peak RSS or a high-water mark
of in-flight partial allocations. Use `ExecutionContext.memoryLimit` to
limit tracked runtime storage (weights included only if allocated under
that context); extra host allocation overhead and model workspace are not
covered by the scheduler's payload budget. Both limits are independent.
A real runtime memory failure is handled as an execution error, not
hidden by expanding a quota or retrying without a limit.

## Failure and ownership

One scheduler instance owns the sessions it creates; it does not expose
mutable sessions or RNG objects. Do not call it concurrently or mutate
the model (including changing weights or architecture) while requests are
outstanding. Detected model revision changes reject submit/tick before
mutation; cancel outstanding requests and construct a fresh scheduler.
Profiles must match the runtime policy when enqueued and when executed.

A catchable model execution error terminates the affected compatible
microbatch and frees its KV reservation. Other groups can proceed.
Previously committed token state is reported before the failure event if
present; uncommitted tokens are never emitted. No automatic replay, global
rollback, or retry on poisoned caches. Caller can explicitly resubmit a
new request. Fatal defects/OOM outside catchable runtime checks are not
recoverable by this API. Token/event callbacks belong in caller code
outside tick; no internal callbacks or asynchronous execution.

Each request's EOS or capacity terminates it independently; a prompt
already equal to capacity produces admission and completion together when
its final prompt slice completes, with no token. No service latency
guaranteed: row/prompt-token limits bound work, not wall-clock
milliseconds; attention work also depends on history. Without chunking a
long prompt must fit `maxPrefillTokens` or is rejected. Smaller chunks
reduce per-round prompt work and allow decode to interleave, at the cost
of additional forward calls, potentially lower prefill throughput, and
more rounds until a long prompt is ready. Chunking does not shrink the
full-lifetime reservation. There is no token-priority policy, request
migration, or streaming HTTP endpoint yet.

The scheduler does not promise identical stochastic tokens across every
batch shape, kernel/ISA or floating-point reduction order. Qualification
compares exact seeded fixtures across Float32/compact INT4/INT8, ragged
history/cache policies, EOS, cancellation, queue limits, runtime failures,
model revision and real microbatch dimensions.

See [generation sessions](GENERATION_SESSION.md) and
[CPU profiling](CPU_PROFILING.md).
