## Loss descriptors for high-level training (value + explicit pred-grad).
import ../core/[alloc, tensor, autograd]
import ../ops/losses
import ../nn/architectures/transformer/models
import ./metrics

type
  LossKind* = enum
    lMSE, lBCE, lBCElogits, lCCE, lFocal, lMaskedToken

  Loss* = object
    kind*: LossKind
    gamma*: Scalar
    alpha*: Scalar
    ignoreId*: int ## jetons ignorés pour `lMaskedToken` (défaut −100)

proc lossMSE*(): Loss = Loss(kind: lMSE)
proc lossBCE*(): Loss = Loss(kind: lBCE)
proc lossBCElogits*(): Loss = Loss(kind: lBCElogits)
proc lossCCE*(): Loss = Loss(kind: lCCE)
proc lossFocal*(gamma = 2.0'f32, alpha = 1.0'f32): Loss =
  Loss(kind: lFocal, gamma: gamma, alpha: alpha)
proc lossMaskedToken*(ignoreId = -100): Loss =
  ## NLL jetons masqués (logits `[B,T,V]`, labels `[B,T]`).
  Loss(kind: lMaskedToken, ignoreId: ignoreId)

proc computeLossTensor*(loss: Loss, pred, yb: Tensor): Tensor =
  ## Scalar loss tensor; attaches to the autograd graph when `pred` is tracked.
  case loss.kind
  of lMSE:
    result = mseLoss(pred, yb)
  of lBCE:
    result = bceLoss(pred, yb)
  of lBCElogits:
    result = bceLogitsLoss(pred, yb)
  of lCCE:
    let lab = extractLabels(yb, pred.shape[0])
    result = cceLoss(pred, lab)
  of lFocal:
    let lab = extractLabels(yb, pred.shape[0])
    result = focalLoss(pred, lab, loss.gamma, loss.alpha)
  of lMaskedToken:
    ## Scalaire détaché : le graphe autograd n'est pas branché sur le softmax jetons.
    let m = maskedTokenLoss(pred, yb, loss.ignoreId)
    result = zeros([1])
    result.basePtr[0] = Scalar(m.loss)

proc computeValue*(loss: Loss, pred, yb: Tensor): float32 =
  var v: float32
  noGrad:
    v = computeLossTensor(loss, pred, yb).basePtr[0]
  v

proc computeGrad*(loss: Loss, pred, yb: Tensor): Tensor =
  case loss.kind
  of lMSE:
    result = mseGrad(pred, yb)
  of lBCE:
    result = bceGrad(pred, yb)
  of lBCElogits:
    result = bceLogitsGrad(pred, yb)
  of lCCE:
    let lab = extractLabels(yb, pred.shape[0])
    result = cceGrad(pred, lab)
  of lFocal:
    let lab = extractLabels(yb, pred.shape[0])
    result = focalGrad(pred, lab, loss.gamma, loss.alpha)
  of lMaskedToken:
    result = maskedTokenLoss(pred, yb, loss.ignoreId).grad
