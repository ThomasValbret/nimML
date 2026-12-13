## Qualification OS hôte (Linux / macOS / Windows) — API commune.
import std/cpuinfo
import nimml/backend/os

block topology:
  let t = detectCpuTopology()
  doAssert t.logicalCpus > 0
  doAssert t.physicalCores > 0
  doAssert t.numaNodes >= 1
  echo "topology logical=", t.logicalCpus, " physical=", t.physicalCores,
       " numa=", t.numaNodes, " P=", t.performanceCores, " E=", t.efficiencyCores

block aligned:
  let p = alignedAlloc(1024, 64)
  doAssert p != nil
  doAssert (cast[uint](p) and 63'u) == 0
  alignedFree(p)
  echo "✔ alignedAlloc"

block timer:
  let t = startOsTimer()
  var x = 0
  for i in 0..<1000: x += i
  doAssert x > 0
  doAssert t.elapsedNs() >= 0
  doAssert preciseNowNs() > 0
  echo "✔ timer"

block affinity:
  echo "pin0=", pinCurrentThread(0)
  echo "OS host qualification: OK"
