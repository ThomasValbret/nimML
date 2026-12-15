## État récurrent SSM pour le décodage — détenu hors Layer (session / appelant).
import ../../../core/[alloc, tensor]
import ./config

type
  SsmRecurrentState* = ref object
    ## h : [B, E, N]  état SSM
    ## conv : [B, E, K-1]  historique causale (ring left-pad)
    h*: Tensor
    conv*: Tensor
    batch*: int
    dInner*: int
    nState*: int
    convKernel*: int
    revision*: uint64

proc newSsmRecurrentState*(batch, dInner, nState, convKernel: int;
                           revision = 0'u64): SsmRecurrentState =
  doAssert batch > 0 and dInner > 0 and nState > 0 and convKernel >= 1
  result = SsmRecurrentState(
    batch: batch, dInner: dInner, nState: nState, convKernel: convKernel,
    revision: revision,
    h: zeros([batch, dInner, nState]),
    conv: zeros([batch, dInner, max(convKernel - 1, 0)]))

proc newSsmRecurrentState*(cfg: SsmConfig; batch: int;
                           revision = 0'u64): SsmRecurrentState =
  let e = cfg.d * cfg.expand
  newSsmRecurrentState(batch, e, cfg.nState, cfg.convKernel, revision)

proc reset*(s: SsmRecurrentState) =
  if s.h != nil: s.h.fill(0.0)
  if s.conv != nil: s.conv.fill(0.0)
