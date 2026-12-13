## Loss descriptors for high-level training (value + explicit pred-grad).
import ../core/[alloc, tensor, autograd]
import ../ops/losses
import ./metrics

type
  LossKind* = enum
    lMSE, lBCE, lBCElogits, lCCE, lFocal

  Loss* = object
    kind*: LossKind
    gamma*: Scalar
    alpha*: Scalar

proc lossMSE*(): Loss = Loss(kind: lMSE)
proc lossBCE*(): Loss = Loss(kind: lBCE)
proc lossBCElogits*(): Loss = Loss(kind: lBCElogits)
proc lossCCE*(): Loss = Loss(kind: lCCE)
proc lossFocal*(gamma = 2.0'f32, alpha = 1.0'f32): Loss =
  Loss(kind: lFocal, gamma: gamma, alpha: alpha)

proc computeLossTensor*(loss: Loss, pred, yb: Tensor): Tensor =
  ## Scalar loss tensor; attaches to the autograd graph when `pred` is tracked.
  case loss.kind
  of lMSE: mseLoss(pred, yb)
  of lBCE: bceLoss(pred, yb)
  of lBCElogits: bceLogitsLoss(pred, yb)
  of lCCE:
    let lab = extractLabels(yb, pred.shape[0])
    cceLoss(pred, lab)
  of lFocal:
    let lab = extractLabels(yb, pred.shape[0])
    focalLoss(pred, lab, loss.gamma, loss.alpha)

proc computeValue*(loss: Loss, pred, yb: Tensor): float32 =
  var v: float32
  noGrad:
    v = computeLossTensor(loss, pred, yb).basePtr[0]
  v

proc computeGrad*(loss: Loss, pred, yb: Tensor): Tensor =
  case loss.kind
  of lMSE: mseGrad(pred, yb)
  of lBCE: bceGrad(pred, yb)
  of lBCElogits: bceLogitsGrad(pred, yb)
  of lCCE:
    let lab = extractLabels(yb, pred.shape[0])
    cceGrad(pred, lab)
  of lFocal:
    let lab = extractLabels(yb, pred.shape[0])
    focalGrad(pred, lab, loss.gamma, loss.alpha)
