## Couche système Linux : allocation alignée / pages larges, affinité,
## topologie (cœurs physiques, NUMA, hybride P/E), timer précis.
## Commentaires en français. API additive pour les autres workers.
when not defined(linux):
  {.error: "backend/os/linux.nim est réservé à Linux".}

import std/[posix, strutils, os, cpuinfo]

type LinuxCpuSet {.importc: "cpu_set_t", header: "<sched.h>".} = object

proc linuxCpuZero(set: var LinuxCpuSet) {.importc: "CPU_ZERO", header: "<sched.h>".}
proc linuxCpuSetBit(cpu: cint; set: var LinuxCpuSet) {.importc: "CPU_SET", header: "<sched.h>".}
proc pthread_getaffinity_np(thread: Pthread; cpusetsize: csize_t;
                            cpuset: ptr LinuxCpuSet): cint {.
  importc: "pthread_getaffinity_np", header: "<pthread.h>".}
proc linuxCpuCount(set: var LinuxCpuSet): cint {.importc: "CPU_COUNT", header: "<sched.h>".}

proc availableLogicalCpus*(): int =
  ## Current thread's allowed CPUs, inherited by a newly created pool.
  ## Fall back to the OS count if the fixed-size Linux mask is unavailable.
  var mask: LinuxCpuSet
  linuxCpuZero(mask)
  if pthread_getaffinity_np(pthread_self(), csize_t(sizeof(mask)), addr mask) == 0:
    let count = int(linuxCpuCount(mask))
    if count > 0: return count
  max(1, countProcessors())

proc pthread_setaffinity_np(thread: Pthread; cpusetsize: csize_t;
                            cpuset: ptr LinuxCpuSet): cint {.
  importc: "pthread_setaffinity_np", header: "<pthread.h>".}
proc madvise(addrx: pointer; length: csize_t; advice: cint): cint {.
  importc: "madvise", header: "<sys/mman.h>".}

const MADV_HUGEPAGE = 14

type
  CpuTopology* = object
    logicalCpus*: int
    physicalCores*: int
    numaNodes*: int
    performanceCores*: int   ## 0 si inconnu / non hybride
    efficiencyCores*: int
    hugePageBytes*: int      ## taille page large préférée (souvent 2 MiB)

  OsTimer* = object
    t0: Timespec

proc preciseNowNs*(): int64 =
  ## Nanosecondes depuis une époque monotone (CLOCK_MONOTONIC).
  var ts: Timespec
  if clock_gettime(CLOCK_MONOTONIC, ts) != 0:
    return 0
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

proc elapsedMs*(t: OsTimer): float64 =
  float64(t.elapsedNs()) / 1e6

proc readSysInt(path: string, default = 0): int =
  try:
    parseInt(readFile(path).strip())
  except CatchableError:
    default

proc detectCpuTopology*(): CpuTopology =
  result.logicalCpus = countProcessors()
  result.physicalCores = result.logicalCpus
  result.numaNodes = 1
  result.hugePageBytes = 2 * 1024 * 1024
  try:
    var nodes = 0
    for kind, path in walkDir("/sys/devices/system/node"):
      let name = path.extractFilename
      if kind == pcDir and name.startsWith("node"):
        inc nodes
    if nodes > 0: result.numaNodes = nodes
  except CatchableError:
    discard
  try:
    var cores: seq[string] = @[]
    for kind, path in walkDir("/sys/devices/system/cpu"):
      let name = path.extractFilename
      if kind == pcDir and name.startsWith("cpu") and name.len > 3 and name[3].isDigit:
        let coreId = readFile(path / "topology/core_id").strip()
        if coreId notin cores: cores.add(coreId)
    if cores.len > 0: result.physicalCores = cores.len
  except CatchableError:
    discard
  try:
    var caps: seq[int] = @[]
    for kind, path in walkDir("/sys/devices/system/cpu"):
      let name = path.extractFilename
      if kind == pcDir and name.startsWith("cpu") and name.len > 3 and name[3].isDigit:
        let capPath = path / "cpu_capacity"
        if fileExists(capPath):
          caps.add(readSysInt(capPath, 0))
    if caps.len > 0:
      let mx = max(caps)
      let mn = min(caps)
      if mx > mn and mx > 0:
        for c in caps:
          if c >= (mx * 3) div 4: inc result.performanceCores
          else: inc result.efficiencyCores
  except CatchableError:
    discard
  try:
    for line in readFile("/proc/meminfo").splitLines():
      if line.startsWith("Hugepagesize:"):
        let parts = line.splitWhitespace()
        if parts.len >= 2:
          result.hugePageBytes = parseInt(parts[1]) * 1024
  except CatchableError:
    discard

proc alignedAlloc*(bytes: int; alignment = 64): pointer =
  if bytes <= 0: return nil
  var p: pointer
  let al = max(alignment, sizeof(pointer))
  if posix_memalign(addr p, csize_t(al), csize_t(bytes)) != 0:
    raise newException(OutOfMemDefect, "alignedAlloc: posix_memalign a échoué")
  p

proc cFree(p: pointer) {.importc: "free", header: "<stdlib.h>".}
proc alignedFree*(p: pointer) =
  if p != nil: cFree(p)

proc hugePageAlloc*(bytes: int; adviseHuge = true): pointer =
  if bytes <= 0: return nil
  let p = mmap(nil, bytes, PROT_READ or PROT_WRITE,
               MAP_PRIVATE or MAP_ANONYMOUS, -1, 0)
  if p == MAP_FAILED or p == nil:
    raise newException(OutOfMemDefect, "hugePageAlloc: mmap a échoué")
  if adviseHuge:
    discard madvise(p, csize_t(bytes), cint(MADV_HUGEPAGE))
  p

proc hugePageFree*(p: pointer; bytes: int) =
  if p != nil and bytes > 0:
    discard munmap(p, bytes)

proc pinCurrentThread*(cpuId: int): bool =
  if cpuId < 0: return false
  var set: LinuxCpuSet
  linuxCpuZero(set)
  linuxCpuSetBit(cint(cpuId), set)
  pthread_setaffinity_np(pthread_self(), csize_t(sizeof(set)), addr set) == 0

proc pinThreadRoundRobin*(workerIndex: int): bool =
  let n = countProcessors()
  if n <= 0: return false
  pinCurrentThread(workerIndex mod n)
