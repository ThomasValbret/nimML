## Included by opencl_training.nim; optional queue instrumentation, not a
## numerical backend. Event failures are data, never substitute compute errors.
const profilingHeader = currentSourcePath().parentDir / "../backend/opencl/profiling.h"
type
  NativeCommandProfile {.importc:"nml_cl_command_profile",bycopy,header:profilingHeader.} = object
    commands,completed,timed,timing_errors,device_ns,bytes: uint64
  NativeProfile {.importc:"nml_cl_profile",bycopy,header:profilingHeader.} = object
    kernels,uploads,downloads: NativeCommandProfile
    allocations,frees,allocated_bytes,allocation_failures: uint64
    live_buffers,live_bytes,peak_bytes: uint64
    timer_resolution_ns,event_release_errors,counter_overflow: uint64
  OpenClCommandProfile* = object
    commands*,completed*,timed*,timingErrors*: uint64
    deviceNanoseconds*,bytes*: uint64
  OpenClProfile* = object
    kernels*,uploads*,downloads*: OpenClCommandProfile
    allocations*,frees*,allocatedBytes*,allocationFailures*: uint64
    liveBuffers*,liveBytes*,peakBytes*: uint64
    timerResolutionNs*,eventReleaseErrors*: uint64
    countersSaturated*: bool

proc nativeOpenProfiled(lib: cstring; cpuTest,index: cint; limit: csize_t;
    output: ptr ptr NativeContext; info: ptr NativeInfo; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_open_profiled",header:profilingHeader,raises:[].}
proc nativeProfile(ctx: ptr NativeContext; output: ptr NativeProfile;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_profile_get",header:profilingHeader,raises:[].}
proc nativeProfileReset(ctx: ptr NativeContext; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_profile_reset",header:profilingHeader,raises:[].}

proc newProfiledOpenClContext*(deviceIndex=0; deviceKind=oclGpu; memoryLimit=0;
                              libraryPath=""): OpenClContext =
  ## Explicit opt-in; fails rather than falling back to an unprofiled queue.
  ## The CPU test device still requires deviceKind=oclCpuTest explicitly.
  if deviceIndex < 0 or deviceIndex > int(high(cint)) or memoryLimit < 0:
    raise newException(OpenClError,"Invalid profiled OpenCL device index or budget")
  new(result)
  var error: ErrorBuffer
  var info: NativeInfo
  checked(nativeOpenProfiled(libraryPath.cstring,cint(ord(deviceKind)),cint(deviceIndex),
    csize_t(memoryLimit),addr result.native,addr info,addr error[0],csize_t(error.len)),error)
  result.info = describe(info,deviceIndex)

proc commandProfile(n: NativeCommandProfile): OpenClCommandProfile =
  OpenClCommandProfile(commands:n.commands,completed:n.completed,timed:n.timed,
    timingErrors:n.timing_errors,deviceNanoseconds:n.device_ns,bytes:n.bytes)

proc profileSnapshot*(ctx: OpenClContext): OpenClProfile =
  ## Atomic value snapshot under the context lock. No commands or transfers.
  ## Aggregation is since reset; live/peak bytes include pre-reset live buffers.
  requireContext(ctx)
  var raw: NativeProfile
  var error: ErrorBuffer
  checked(nativeProfile(ctx.native,addr raw,addr error[0],csize_t(error.len)),error)
  OpenClProfile(kernels:commandProfile(raw.kernels),uploads:commandProfile(raw.uploads),
    downloads:commandProfile(raw.downloads),allocations:raw.allocations,frees:raw.frees,
    allocatedBytes:raw.allocated_bytes,allocationFailures:raw.allocation_failures,
    liveBuffers:raw.live_buffers,liveBytes:raw.live_bytes,peakBytes:raw.peak_bytes,
    timerResolutionNs:raw.timer_resolution_ns,eventReleaseErrors:raw.event_release_errors,
    countersSaturated:raw.counter_overflow != 0)

proc resetProfile*(ctx: OpenClContext) =
  ## Clears cumulative counters only. Existing buffers, data and optimizer
  ## state remain untouched; peak restarts at the current live-byte baseline.
  requireContext(ctx)
  var error: ErrorBuffer
  checked(nativeProfileReset(ctx.native,addr error[0],csize_t(error.len)),error)

proc timingsComplete*(p: OpenClProfile): bool =
  ## A valid zero-command snapshot is complete. Zero duration can be valid
  ## at timer resolution; never fabricate a duration for missing events.
  if p.countersSaturated or p.eventReleaseErrors != 0 or p.timerResolutionNs == 0:
    return false
  for group in [p.kernels,p.uploads,p.downloads]:
    if group.commands != group.completed or group.completed != group.timed or
        group.timingErrors != 0:
      return false
  true
