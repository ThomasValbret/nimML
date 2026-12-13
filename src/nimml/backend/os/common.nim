## API OS portable minimale (repli hors Linux jusqu'aux modules dédiés).
## Sur Linux, `backend/os/linux.nim` fournit les implémentations riches.
import std/[cpuinfo, times]

type
  CpuTopology* = object
    logicalCpus*: int
    physicalCores*: int
    numaNodes*: int
    performanceCores*: int
    efficiencyCores*: int
    hugePageBytes*: int

proc detectCpuTopologyPortable*(): CpuTopology =
  result.logicalCpus = countProcessors()
  result.physicalCores = result.logicalCpus
  result.numaNodes = 1
  result.hugePageBytes = 4096

proc epochTimerMs*(): float64 =
  ## Timer portable (epoch) — moins précis que CLOCK_MONOTONIC Linux.
  epochTime() * 1e3
