## Fondations TensorOf — alias F32, factories Of, conversions.
import std/[typetraits, atomics]
import nimml

block aliases:
  doAssert Tensor is TensorOf[float32]
  doAssert TensorF32 is TensorOf[float32]
  var a: Tensor = zeros([2, 3])
  var b: TensorF32 = a
  var c: TensorOf[float32] = b
  doAssert c.shape == @[2, 3]
  doAssert c.device.kind == dkCpu
  doAssert dtypeOf(float32) == dtFloat32
  doAssert dtypeName(dtFloat32) == "F32"

block zeros_ones_unchanged:
  let z = zeros([4])
  let o = ones([4])
  doAssert z[0] == 0.0'f32
  doAssert o[0] == 1.0'f32
  doAssert z.layout.offset == 0

block zeros_of_types:
  let f64 = zerosOf[float64]([3])
  doAssert f64[0] == 0.0'f64
  f64[1] = 2.5
  doAssert f64[1] == 2.5'f64
  let i32 = onesOf[int32]([2, 2])
  doAssert i32[0, 0] == 1'i32
  let b = zerosOf[bool]([4])
  doAssert b[0] == false
  b[2] = true
  doAssert b[2] == true

block to_convert:
  let a = full([3], 1.5'f32)
  doAssert a is Tensor
  let b = a.to(float64)
  doAssert b is TensorOf[float64]
  doAssert abs(b[0] - 1.5'f64) < 1e-12
  let c = fullOf[float64]([2], 3.25'f64)
  doAssert c[0] == 3.25'f64
  let ids = onesOf[int32]([3])
  let asF = ids.to(float32)
  doAssert asF[0] == 1.0'f32

block no_grad_on_int:
  var t = zerosOf[int32]([2])
  var raised = false
  try:
    t.requiresGrad = true
  except TensorError:
    raised = true
  doAssert raised
  doAssert t.requiresGrad == false

block only_f32_autograd:
  var t = zerosOf[float64]([2])
  var raised = false
  try: t.requiresGrad = true
  except TensorError: raised = true
  doAssert raised
  static: doAssert not compiles(zerosOf[string]([1]))

block storage_compat:
  let buf = newBuffer(4)
  let t = unsafeTensor(buf, [2, 2], [2, 1], 0)
  doAssert unsafeBuf(t) == buf
  doAssert sameBuffer(t, t)

proc checkStorageLifetime[T]() =
  var used: Atomic[int]
  setThreadMemoryAccount(addr used, 1_000_000)
  try:
    block:
      var tensor = zerosOf[T]([4, 4])
      var view = tensor.reshape([16])
      doAssert used.load > 0
      tensor = nil
      doAssert used.load > 0  # view still owns the storage
      doAssert view.numel == 16
      view = nil
    doAssert used.load == 0, "storage allocation leaked for " & name(T)
  finally:
    clearThreadMemoryAccount()

block memory_lifetime:
  checkStorageLifetime[float32]()
  checkStorageLifetime[float64]()
  checkStorageLifetime[int32]()
  checkStorageLifetime[int64]()
  checkStorageLifetime[int8]()
  checkStorageLifetime[bool]()

echo "test_dtype_tensorof: OK"
