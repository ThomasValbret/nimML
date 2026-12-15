## Liste blanche opérateurs / attributs ONNX (sous-ensemble v1).
import std/strutils
import ./error

const
  OnnxSupportedOps* = [
    "Gemm", "MatMul", "Add", "Mul",
    "Relu", "Sigmoid", "Tanh", "Gelu", "Softmax",
    "Conv", "MaxPool", "AveragePool",
    "BatchNormalization", "LayerNormalization",
    "Reshape", "Transpose", "Concat", "Flatten"
  ]

  OnnxDefaultOpset* = 13
  OnnxLayerNormOpset* = 17
  OnnxMaxFileBytes* = 32 * 1024 * 1024

proc isSupportedOp*(opType: string): bool =
  for o in OnnxSupportedOps:
    if o == opType: return true
  false

proc supportedOpsList*(): string =
  OnnxSupportedOps.join(", ")

proc requireSupportedOp*(opType: string) =
  if not isSupportedOp(opType):
    onnxError("unsupported operator '" & opType & "' (supported: " &
              supportedOpsList() & ")")
