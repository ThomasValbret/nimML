## API experte Tensor — zéro validation, contrats sur l'appelant.
##
## Importer explicitement `nimml/core/tensor_unsafe` (non réexporté par la
## façade `import nimml`). Les symboles `unsafe*` construisent ou exposent
## la géométrie sans vérifier le span buffer ni attacher Autograd.
##
## Contrats (UB si violés) :
## - `storage.len` couvre `offset + max index logique` (ou numel == 0)
## - `shape.len == strides.len`, `shape[i] >= 0`, `offset >= 0`
## - Les kernels chauds peuvent lire `unsafeBuf` / `unsafeData` sans revalidation
##
## Préférer l'API publique (`reshape`, `transpose`, …) hors kernels custom.
##
## Les accessors sont définis dans `tensor.nim` (même module que les champs
## privés) et réexportés ici pour un point d'entrée documenté.
import ./[alloc, dtype, tensor]

export alloc, dtype
export tensor.Tensor, tensor.TensorOf, tensor.TensorF32, tensor.TensorF64,
       tensor.TensorI32, tensor.TensorI64, tensor.TensorBool, tensor.TensorError,
       tensor.sameBuffer, tensor.basePtr
export tensor.unsafeReshape, tensor.unsafeTranspose, tensor.unsafeSlice,
       tensor.unsafeBroadcastTo, tensor.unsafeTensor, tensor.unsafeTensorOf
export tensor.unsafeBuf, tensor.unsafeStorage, tensor.unsafeData, tensor.unsafeOffset,
       tensor.unsafeStrides, tensor.unsafeShape, tensor.unsafeBasePtr
