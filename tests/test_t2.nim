import std/math
import nimml

proc approx(a, b, eps: float): bool = abs(a - b) <= eps * max(1.0, max(abs(a), abs(b)))

block elementwise:
  let a = full([4096], 1.5)
  let b = full([4096], 2.5)
  let c = a + b
  doAssert approx(c[0], 4.0, 1e-6)
  let d = a * b
  doAssert approx(d[0], 3.75, 1e-6)

block reduce:
  let a = ones([1_000_000])
  doAssert approx(a.sum(), 1_000_000.0, 1e-4)
  doAssert approx(a.mean(), 1.0, 1e-6)
  let b = full([1_000_000], 3.0)
  doAssert approx(dot(a, b), 3_000_000.0, 1e-4)

block unaire:
  let x = full([1024], 0.0)
  sigmoidInPlace(x)
  doAssert approx(x[0], 0.5, 1e-5)
  let t = full([1024], 0.0)
  tanhInPlace(t)
  doAssert approx(t[0], 0.0, 1e-5)
  tanhInPlace(x)  # tanh(sigmoid(0)) = tanh(0.5)
  doAssert approx(x[0], tanh(0.5), 1e-5)
  let y = full([1024], 1.0); expInPlace(y)
  doAssert approx(y[0], E.float32, 1e-4)
  let z = full([1024], 2.0); logInPlace(z)
  doAssert approx(z[0], ln(2.0).float32, 1e-4)
  let r = full([1024], -1.0); reluInPlace(r)
  doAssert approx(r[0], 0.0, 1e-6)

block broadcast:
  let a = ones([4, 1])
  let av = a.broadcastTo([4, 6])
  doAssert av.shape == @[4, 6] and av.strides[1] == 0
  doAssert av[0, 0] == 1.0 and av[0, 5] == 1.0

block parallel_equal:
  let big = full([200_000], 1.0)
  doAssert approx(big.sum(), 200_000.0, 1e-3)

block pool_each_index_once:
  ## Correctif revue : chaque indice exactement une fois (tailles impaires).
  for n in [1, 7, 63, 64, 65, 1000, 32768, 40000]:
    let hits = cast[ptr UncheckedArray[int]](allocShared0(n * sizeof(int)))
    try:
      parallelForChunks(n, proc(t0, t1: int) {.gcsafe.} =
        for i in t0..<t1:
          hits[i] = hits[i] + 1)
      for i in 0..<n:
        doAssert hits[i] == 1, "index " & $i & " hit " & $hits[i] & " (n=" & $n & ")"
    finally:
      deallocShared(hits)

block nested_parallel:
  ## inWorker -> sequentiel imbrique (anti-recursion) ; pas de deadlock.
  parallelForChunks(4, proc(t0, t1: int) {.gcsafe.} =
    var local = 0
    parallelForChunks(8, proc(a, b: int) {.gcsafe.} =
      for i in a..<b: inc local)
    doAssert local == 8
    discard t0 + t1)

shutdownPool()
echo "T2 OK"
