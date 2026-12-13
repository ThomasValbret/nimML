## Qualification couche OS Linux (allocation, topologie, timer, affinité).
import std/cpuinfo
import nimml/backend/os

when defined(linux):
  block topology:
    let t = detectCpuTopology()
    doAssert t.logicalCpus == countProcessors()
    doAssert t.logicalCpus > 0
    doAssert t.physicalCores > 0
    doAssert t.numaNodes >= 1
    doAssert t.hugePageBytes >= 4096
    echo "topology logical=", t.logicalCpus, " physical=", t.physicalCores,
         " numa=", t.numaNodes, " P=", t.performanceCores, " E=", t.efficiencyCores,
         " hugepage=", t.hugePageBytes

  block aligned_alloc:
    let p = alignedAlloc(4096, 64)
    doAssert p != nil
    doAssert (cast[uint](p) and 63'u) == 0
    cast[ptr UncheckedArray[uint8]](p)[0] = 1
    alignedFree(p)
    echo "✔ alignedAlloc 64 B"

  block huge_page_best_effort:
    let n = 2 * 1024 * 1024
    let p = hugePageAlloc(n, adviseHuge = true)
    doAssert p != nil
    cast[ptr UncheckedArray[uint8]](p)[0] = 7
    cast[ptr UncheckedArray[uint8]](p)[n - 1] = 9
    hugePageFree(p, n)
    echo "✔ hugePageAlloc/madvise (best-effort)"

  block timer:
    let t = startOsTimer()
    var x = 0
    for i in 0..<10000: x += i
    doAssert x > 0
    let ns = t.elapsedNs()
    doAssert ns >= 0
    doAssert preciseNowNs() > 0
    echo "✔ OsTimer elapsedNs=", ns

  block affinity_best_effort:
    ## Peut échouer en conteneur restreint : on n'exige pas le succès.
    let ok = pinCurrentThread(0)
    echo "pinCurrentThread(0)=", ok
    discard pinThreadRoundRobin(1)
    echo "✔ affinité best-effort"

  echo "OS Linux qualification: OK"
else:
  echo "skip test_os_linux (not Linux)"
