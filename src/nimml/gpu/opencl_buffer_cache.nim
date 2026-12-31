## Explicit per-context buffer reuse; independent of event instrumentation.
const bufferCacheHeader = currentSourcePath().parentDir / "../backend/opencl/buffer_cache.h"
type
  NativeCacheStats {.importc:"nml_cl_cache_stats",bycopy,header:bufferCacheHeader.} = object
    limit_bytes,cached_bytes,cached_buffers,live_bytes,reserved_bytes: uint64
    peak_reserved_bytes: uint64
    create_calls,native_creates,release_calls,reuses,evictions: uint64
    release_errors,counter_overflow,blocked: uint64
  OpenClBufferCacheStats* = object
    limitBytes*,cachedBytes*,cachedBuffers*,liveBytes*,reservedBytes*: uint64
    peakReservedBytes*: uint64
    createCalls*,nativeCreates*,releaseCalls*,reuses*,evictions*: uint64
    releaseErrors*: uint64
    countersSaturated*,reuseBlocked*: bool

proc nativeCacheSetLimit(ctx: ptr NativeContext; bytes: csize_t;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_cache_set_limit",header:bufferCacheHeader,raises:[].}
proc nativeCacheTrim(ctx: ptr NativeContext; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_cache_trim",header:bufferCacheHeader,raises:[].}
proc nativeCacheGet(ctx: ptr NativeContext; output: ptr NativeCacheStats;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_cache_get",header:bufferCacheHeader,raises:[].}

proc setBufferCacheLimit*(ctx: OpenClContext; maxBytes: int) =
  ## Opt-in. Exact-size reuse of exclusively released cl_mem storage.
  ## Zero disables and evicts all idle buffers; at most 128 idle entries.
  ## The context memoryLimit includes both live and cached buffer payload.
  requireContext(ctx)
  if maxBytes < 0: raise newException(OpenClError,"Negative OpenCL cache limit")
  var error: ErrorBuffer
  checked(nativeCacheSetLimit(ctx.native,csize_t(maxBytes),addr error[0],
                              csize_t(error.len)),error)

proc trimBufferCache*(ctx: OpenClContext) =
  ## Release idle storage without changing the configured cache limit.
  requireContext(ctx)
  var error: ErrorBuffer
  checked(nativeCacheTrim(ctx.native,addr error[0],csize_t(error.len)),error)

proc bufferCacheSnapshot*(ctx: OpenClContext): OpenClBufferCacheStats =
  ## Lifetime native create/release/reuse counters and live+idle payload.
  ## Separate from resetProfile: no event symbols or device commands needed.
  requireContext(ctx)
  var raw: NativeCacheStats
  var error: ErrorBuffer
  checked(nativeCacheGet(ctx.native,addr raw,addr error[0],csize_t(error.len)),error)
  OpenClBufferCacheStats(limitBytes:raw.limit_bytes,cachedBytes:raw.cached_bytes,
    cachedBuffers:raw.cached_buffers,liveBytes:raw.live_bytes,reservedBytes:raw.reserved_bytes,
    peakReservedBytes:raw.peak_reserved_bytes,createCalls:raw.create_calls,
    nativeCreates:raw.native_creates,releaseCalls:raw.release_calls,reuses:raw.reuses,
    evictions:raw.evictions,releaseErrors:raw.release_errors,
    countersSaturated:raw.counter_overflow!=0,reuseBlocked:raw.blocked!=0)
