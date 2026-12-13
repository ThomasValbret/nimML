## Couche système Windows : allocation alignée, topologie, timer QPC, affinité.
when not defined(windows):
  {.error: "backend/os/windows.nim est réservé à Windows".}

import std/cpuinfo

type
  CpuTopology* = object
    logicalCpus*: int
    physicalCores*: int
    numaNodes*: int
    performanceCores*: int
    efficiencyCores*: int
    hugePageBytes*: int

  OsTimer* = object
    t0: int64

proc QueryPerformanceCounter(lp: var int64): int32 {.
  importc: "QueryPerformanceCounter", header: "<windows.h>", stdcall.}
proc QueryPerformanceFrequency(lp: var int64): int32 {.
  importc: "QueryPerformanceFrequency", header: "<windows.h>", stdcall.}
proc _aligned_malloc(size, alignment: csize_t): pointer {.
  importc: "_aligned_malloc", header: "<malloc.h>".}
proc _aligned_free(p: pointer) {.importc: "_aligned_free", header: "<malloc.h>".}
proc GetCurrentThread(): pointer {.importc: "GetCurrentThread", header: "<windows.h>", stdcall.}
proc SetThreadAffinityMask(h: pointer; mask: uint): uint {.
  importc: "SetThreadAffinityMask", header: "<windows.h>", stdcall.}
proc GetActiveProcessorCount(g: uint32): uint32 {.
  importc: "GetActiveProcessorCount", header: "<windows.h>", stdcall.}

const ALL_PROCESSOR_GROUPS = 0xFFFF'u32

proc qpcFreq(): int64 =
  var f: int64
  discard QueryPerformanceFrequency(f)
  if f == 0: 1 else: f

proc preciseNowNs*(): int64 =
  var c: int64
  discard QueryPerformanceCounter(c)
  # c * 1e9 / freq
  (c * 1_000_000_000'i64) div qpcFreq()

proc startOsTimer*(): OsTimer =
  var c: int64
  discard QueryPerformanceCounter(c)
  OsTimer(t0: c)

proc elapsedNs*(t: OsTimer): int64 =
  var c: int64
  discard QueryPerformanceCounter(c)
  ((c - t.t0) * 1_000_000_000'i64) div qpcFreq()

proc elapsedMs*(t: OsTimer): float64 = float64(t.elapsedNs()) / 1e6

proc detectCpuTopology*(): CpuTopology =
  result.logicalCpus = countProcessors()
  let apc = int(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS))
  if apc > 0: result.logicalCpus = apc
  result.physicalCores = result.logicalCpus
  result.numaNodes = 1
  result.hugePageBytes = 2 * 1024 * 1024

proc alignedAlloc*(bytes: int; alignment = 64): pointer =
  if bytes <= 0: return nil
  let p = _aligned_malloc(csize_t(bytes), csize_t(max(alignment, 16)))
  if p == nil:
    raise newException(OutOfMemDefect, "alignedAlloc Windows a échoué")
  p

proc alignedFree*(p: pointer) =
  if p != nil: _aligned_free(p)

proc hugePageAlloc*(bytes: int; adviseHuge = true): pointer =
  ## Windows large pages nécessitent SeLockMemoryPrivilege — repli aligned.
  discard adviseHuge
  alignedAlloc(bytes, 64)

proc hugePageFree*(p: pointer; bytes: int) =
  discard bytes
  alignedFree(p)

proc pinCurrentThread*(cpuId: int): bool =
  if cpuId < 0 or cpuId >= 64: return false
  let mask = 1'u shl cpuId
  SetThreadAffinityMask(GetCurrentThread(), mask) != 0

proc pinThreadRoundRobin*(workerIndex: int): bool =
  let n = countProcessors()
  if n <= 0: return false
  pinCurrentThread(workerIndex mod min(n, 64))
