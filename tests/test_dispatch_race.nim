## Qualification course : N threads appellent dispatch/GEMM à froid (sans préchauffage).
## Inclure sous ASan/UBSan et stress pool ; TSan optionnel hors CI (absent du workflow).
import std/atomics
import nimml

const
  NThreads = 8
  Rounds = 32
  VecN = 128
  MatN = 64

type WorkerArg = object
  id: int
  isaSlot: ptr Atomic[cint]
  fail: ptr Atomic[cint]

proc worker(arg: WorkerArg) {.thread.} =
  ## Premier appel concurrent : ensureDispatch + noyaux + petit matmul.
  let isa = activeIsa()
  arg.isaSlot[].store(cint(ord(isa)), moRelaxed)
  var a = newSeq[Scalar](VecN)
  var b = newSeq[Scalar](VecN)
  var d = newSeq[Scalar](VecN)
  for i in 0..<VecN:
    a[i] = Scalar(i + 1) * 0.01'f32
    b[i] = Scalar(VecN - i) * 0.01'f32
  addPS(cast[ptr UncheckedArray[Scalar]](addr d[0]),
        cast[ptr UncheckedArray[Scalar]](addr a[0]),
        cast[ptr UncheckedArray[Scalar]](addr b[0]), VecN)
  discard sumRangePS(cast[ptr UncheckedArray[Scalar]](addr d[0]), VecN)
  let A = ones([MatN, MatN])
  let B = ones([MatN, MatN])
  let C = zeros([MatN, MatN])
  matmul(C, A, B)
  if abs(C.basePtr[0] - Scalar(MatN)) > 1e-3'f32:
    discard arg.fail[].fetchAdd(1)
  if activeIsa() != isa:
    discard arg.fail[].fetchAdd(1)

block coldConcurrentDispatch:
  ## Process frais : aucun ensureDispatch avant le spawn du premier round.
  for round in 0..<Rounds:
    var isaSlots: array[NThreads, Atomic[cint]]
    var fail: Atomic[cint]
    fail.store(0, moRelaxed)
    for i in 0..<NThreads:
      isaSlots[i].store(-1, moRelaxed)
    var threads: array[NThreads, Thread[WorkerArg]]
    for i in 0..<NThreads:
      createThread(threads[i], worker, WorkerArg(
        id: i, isaSlot: addr isaSlots[i], fail: addr fail))
    for i in 0..<NThreads:
      joinThread(threads[i])
    doAssert fail.load() == 0, "dispatch race round=" & $round
    let refIsa = isaSlots[0].load()
    doAssert refIsa >= 0
    for i in 1..<NThreads:
      doAssert isaSlots[i].load() == refIsa,
        "ISA divergente round=" & $round & " t0=" & $refIsa & " t" & $i & "=" &
          $isaSlots[i].load()
  echo "✔ cold concurrent dispatch ×", Rounds, " (threads=", NThreads, ")"

block forceIsaUnderContention:
  ## forceIsaForTests + lecteurs concurrents restent cohérents.
  var one = [1.0'f32]
  proc reader(_: int) {.thread.} =
    var local = [1.0'f32]
    for _ in 0..<200:
      discard activeIsa()
      discard sumRangePS(cast[ptr UncheckedArray[Scalar]](addr local[0]), 1)
  var readers: array[4, Thread[int]]
  for i in 0..<4:
    createThread(readers[i], reader, i)
  for _ in 0..<50:
    forceIsaForTests(isaScalar)
    when defined(amd64) or defined(i386):
      if hardwareAvx2Fma(): forceIsaForTests(isaAvx2Fma)
      if hardwareAvx512Fma(): forceIsaForTests(isaAvx512Fma)
    elif defined(arm64) or defined(aarch64):
      if hardwareNeon(): forceIsaForTests(isaNeon)
  for i in 0..<4:
    joinThread(readers[i])
  discard one
  forceIsaForTests(detectCpuIsa())
  echo "✔ forceIsaForTests under contention"

echo "dispatch race OK isa=", cpuIsaName(activeIsa())
