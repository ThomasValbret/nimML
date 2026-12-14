## Erreurs ONNX — préfixe stable `onnx:` pour messages utilisateur.
type
  OnnxError* = object of CatchableError

proc onnxError*(msg: string) {.noinline, noreturn.} =
  raise newException(OnnxError, "onnx: " & msg)
