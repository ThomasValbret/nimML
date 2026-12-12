import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type
  SeqActKind* = enum saRelu, saGelu, saSilu
  SeqActLayer* = ref object of Layer
    kind*: SeqActKind
    saved: Tensor

proc seqActivation*(kind: SeqActKind): SeqActLayer =
  SeqActLayer(name: "seqActivation", training: true, kind: kind)

proc logistic(x: float64): float64 =
  if x >= 0: 1.0/(1.0+exp(-x))
  else:
    let e = exp(x)
    e/(1.0+e)

proc actValue*(kind: SeqActKind, x: float64): float64 =
  case kind
  of saRelu: max(0.0,x)
  of saSilu: x*logistic(x)
  of saGelu:
    0.5*x*(1.0+tanh(sqrt(2.0/PI)*(x+0.044715*x*x*x)))

proc actDerivative*(kind: SeqActKind, x: float64): float64 =
  case kind
  of saRelu: (if x > 0: 1.0 else: 0.0)
  of saSilu:
    let s = logistic(x)
    s + x*s*(1.0-s)
  of saGelu:
    let a = sqrt(2.0/PI)
    let t = tanh(a*(x+0.044715*x*x*x))
    0.5*(1.0+t)+0.5*x*(1.0-t*t)*a*(1.0+3.0*0.044715*x*x)

method forward*(l: SeqActLayer, x: Tensor): Tensor =
  let xc = x.contiguous
  result = empty(x.shape)
  for i in 0..<x.numel:
    result.basePtr[i] = Scalar(actValue(l.kind,float64(xc.basePtr[i])))
  l.saved = if l.training: trCopy(xc) else: nil

method backward*(l: SeqActLayer, gy: Tensor): Tensor =
  trCheck(l.saved != nil and gy.shape == l.saved.shape, "activation cache")
  let gc = gy.contiguous
  result = empty(gy.shape)
  for i in 0..<gy.numel:
    result.basePtr[i] = gc.basePtr[i]*Scalar(actDerivative(l.kind,float64(l.saved.basePtr[i])))
  l.saved = nil

