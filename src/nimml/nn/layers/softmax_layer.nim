## Softmax Layer — rang 2 [N, C], axis dernière dim (aligné `ops/losses.softmax`).
import ../../core/tensor
import ../../ops/losses
import ../layer

type
  SoftmaxLayer* = ref object of Layer

proc softmaxLayer*(name = ""): SoftmaxLayer =
  SoftmaxLayer(name: name, training: true)

method forward*(l: SoftmaxLayer; x: Tensor): Tensor =
  discard l
  if x.shape.len != 2:
    raise newException(ValueError, "SoftmaxLayer: expected rank-2 [N,C], got " & $x.shape)
  softmax(x)

method backward*(l: SoftmaxLayer; gy: Tensor): Tensor =
  ## Backward Softmax non implémenté pour l’import ONNX (inférence).
  discard l
  raise newException(ValueError, "SoftmaxLayer.backward not implemented")
