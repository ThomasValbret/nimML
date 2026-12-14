## Module expert `tensor_unsafe` — construction sans validation.
import nimml/core/tensor_unsafe

block construct:
  let buf = newBuffer(4)
  let t = unsafeTensor(buf, [2, 2], [2, 1], 0)
  doAssert unsafeBuf(t) == buf
  doAssert unsafeOffset(t) == 0
  doAssert unsafeShape(t) == @[2, 2]
  doAssert unsafeStrides(t) == @[2, 1]
  doAssert unsafeData(t) == buf.data
  doAssert unsafeBasePtr(t) == t.basePtr

block view_helpers:
  let t = unsafeTensor(newBuffer(6), [2, 3], [3, 1], 0)
  let r = unsafeReshape(t, [3, 2])
  doAssert sameBuffer(r, t)
  doAssert unsafeShape(r) == @[3, 2]
  let tr = unsafeTranspose(t)
  doAssert unsafeShape(tr) == @[3, 2]
  let sl = unsafeSlice(t, 0, 1, 2)
  doAssert unsafeShape(sl) == @[1, 3]
  let br = unsafeBroadcastTo(unsafeTensor(newBuffer(3), [1, 3], [3, 1], 0), [4, 3])
  doAssert unsafeShape(br) == @[4, 3]
  doAssert unsafeStrides(br)[0] == 0

echo "test_tensor_unsafe: OK"
