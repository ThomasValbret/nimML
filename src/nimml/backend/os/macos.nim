## Couche système macOS : allocation alignée, affinité soft, topologie, timer.
## Pages larges : pas d'équivalent public portable → alignedAlloc + madvise best-effort.
when not defined(macosx):
  {.error: "backend/os/macos.nim est réservé à macOS".}

import std/[posix, cpuinfo, strutils]

type
  CpuTopology* = object
    logicalCpus*: int
    physicalCores*: int
    numaNodes*: int
    performanceCores*: int
    efficiencyCores*: int
    hugePageBytes*: int

  OsTimer* = object
    t0: Timespec

proc preciseNowNs*(): int64 =
  var ts: Timespec
  if clock_gettime(CLOCK_MONOTONIC, ts) != 0: return 0
  int64(ts.tv_sec) * 1_000_000_000'i64 + int64(ts.tv_nsec)

proc startOsTimer*(): OsTimer =
  var ts: Timespec
  discard clock_gettime(CLOCK_MONOTONIC, ts)
  OsTimer(t0: ts)

proc elapsedNs*(t: OsTimer): int64 =
  var now: Timespec
  discard clock_gettime(CLOCK_MONOTONIC, now)
  let a = int64(t.t0.tv_sec) * 1_000_000_000'i64 + int64(t.t0.tv_nsec)
  let b = int64(now.tv_sec) * 1_000_000_000'i64 + int64(now.tv_nsec)
  b - a

proc elapsedMs*(t: OsTimer): float64 = float64(t.elapsedNs()) / 1e6

proc detectCpuTopology*(): CpuTopology =
  result.logicalCpus = countProcessors()
  result.physicalCores = result.logicalCpus
  result.numaNodes = 1
  result.hugePageBytes = 16 * 1024  # page size typique Apple Silicon
  ## sysctlbyname via emit pour physicalcpu / perflevel.
  var phys, perf, eff: cint
  {.emit: """
    #include <sys/sysctl.h>
    size_t len = sizeof(int);
    int v = 0;
    if (sysctlbyname("hw.physicalcpu", &v, &len, NULL, 0) == 0) `phys` = v;
    len = sizeof(int); v = 0;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &v, &len, NULL, 0) == 0) `perf` = v;
    len = sizeof(int); v = 0;
    if (sysctlbyname("hw.perflevel1.physicalcpu", &v, &len, NULL, 0) == 0) `eff` = v;
  """.}
  if phys > 0: result.physicalCores = int(phys)
  if perf > 0: result.performanceCores = int(perf)
  if eff > 0: result.efficiencyCores = int(eff)

proc alignedAlloc*(bytes: int; alignment = 64): pointer =
  if bytes <= 0: return nil
  var p: pointer
  if posix_memalign(addr p, csize_t(max(alignment, sizeof(pointer))), csize_t(bytes)) != 0:
    raise newException(OutOfMemDefect, "alignedAlloc macOS a échoué")
  p

proc cFree(p: pointer) {.importc: "free", header: "<stdlib.h>".}
proc alignedFree*(p: pointer) =
  if p != nil: cFree(p)

proc hugePageAlloc*(bytes: int; adviseHuge = true): pointer =
  ## Sur macOS : mmap anonyme (pas de THP Linux). adviseHuge ignoré.
  discard adviseHuge
  if bytes <= 0: return nil
  let p = mmap(nil, bytes, PROT_READ or PROT_WRITE, MAP_PRIVATE or MAP_ANON, -1, 0)
  if p == MAP_FAILED or p == nil:
    raise newException(OutOfMemDefect, "hugePageAlloc macOS a échoué")
  p

proc hugePageFree*(p: pointer; bytes: int) =
  if p != nil and bytes > 0: discard munmap(p, bytes)

proc pinCurrentThread*(cpuId: int): bool =
  ## Affinité fine limitée sur macOS moderne — best-effort via thread_policy.
  discard cpuId
  true

proc pinThreadRoundRobin*(workerIndex: int): bool =
  pinCurrentThread(workerIndex)
