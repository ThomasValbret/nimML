## Dtypes runtime (IO / manifeste) et métadonnées Device / Layout.
## Le hot path reste monomorphisé via `TensorOf[T]` (voir `tensor.nim`).

import ./float16
export float16

type
  DType* = enum
    dtFloat64
    dtFloat32
    dtFloat16
    dtBFloat16
    dtInt64
    dtInt32
    dtInt8
    dtBool
    ## Int4 : format quantifié packé — hors enum élément (`TensorOf`).

  DeviceKind* = enum
    dkCpu

  Device* = object
    kind*: DeviceKind

  TensorLayout* = object
    shape*: seq[int]
    strides*: seq[int]
    offset*: int

const
  defaultCpu* = Device(kind: dkCpu)

proc dtypeOf*(T: typedesc): DType =
  when T is float64: dtFloat64
  elif T is float32: dtFloat32
  elif T is Float16: dtFloat16
  elif T is BFloat16: dtBFloat16
  elif T is int64: dtInt64
  elif T is int32: dtInt32
  elif T is int8: dtInt8
  elif T is bool: dtBool
  else:
    {.error: "dtypeOf: type d'élément non supporté".}

proc dtypeName*(d: DType): string =
  case d
  of dtFloat64: "F64"
  of dtFloat32: "F32"
  of dtFloat16: "F16"
  of dtBFloat16: "BF16"
  of dtInt64: "I64"
  of dtInt32: "I32"
  of dtInt8: "I8"
  of dtBool: "BOOL"

proc elemSize*(d: DType): int =
  case d
  of dtFloat64, dtInt64: 8
  of dtFloat32, dtInt32: 4
  of dtFloat16, dtBFloat16: 2
  of dtInt8, dtBool: 1

proc elemSize*(T: typedesc): int {.inline.} = sizeof(T)

proc layoutOf*(shape, strides: openArray[int]; offset: int): TensorLayout =
  TensorLayout(shape: @shape, strides: @strides, offset: offset)
