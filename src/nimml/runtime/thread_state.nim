## Synchronous pool jobs inherit execution policy, not mutable RNG state.
## A managed context reference keeps policy alive for the synchronous job.
type RuntimeThreadState* = object
  context*: RootRef
  deterministic*: bool
  noGradDepth*: int

var runtimeThreadState* {.threadvar.}: RuntimeThreadState
