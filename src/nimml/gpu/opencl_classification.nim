## Included by opencl_training.nim after finite/scalar helpers.
## Sparse labels use detached FP32 [batch,1] exact integers, not one-hot data.
type OpenClLossKind* = enum
  oclMse, oclSparseCrossEntropy

const classificationHeader = currentSourcePath().parentDir / "../backend/opencl/classification.h"
proc nativeClassify(x,labels: ptr NativeBuffer; rows,cols,op: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,header:classificationHeader,importc:"nml_cl_classify",raises:[].}

proc classificationOp(logits,labels: OpenClTensor; op: cint): OpenClTensor =
  requireTensor(logits)
  if logits.dims.len != 2 or logits.dims[1] < 1 or logits.dims[1] > 16_777_216:
    raise newException(OpenClError,"Classification requires rank-2 logits and 1..2^24 classes")
  if op != 0:
    requirePair(logits,labels)
    if logits.dims[0] < 1 or logits.dims[1] < 2 or labels.dims != @[logits.dims[0],1]:
      raise newException(OpenClError,"Sparse classification requires nonempty logits and [batch,1] labels")
  let dims = if op == 1 or op == 3: @[logits.dims[0],1] else: logits.dims
  result = outputTensor(logits.owner,dims)
  var error: ErrorBuffer
  try:
    let target = if op == 0: logits.native else: labels.native
    checked(nativeClassify(logits.native,target,cint(logits.dims[0]),cint(logits.dims[1]),
      op,addr result.native,addr error[0],csize_t(error.len)),error)
    # Invalid labels/nonfinite logits poison the whole affected row before
    # any unsafe integer conversion or indexing. Only a finite flag returns.
    requireFinite(result)
  except:
    close(result)
    raise

proc softmax*(logits: OpenClTensor): OpenClTensor =
  ## Row-normalized probabilities, stable max subtraction; no host tensor copy.
  classificationOp(logits,nil,0)

proc sparseCrossEntropyGradient*(logits,labels: OpenClTensor): OpenClTensor =
  ## (softmax - onehot) / batch, NOT divided by the number of classes.
  classificationOp(logits,labels,2)

proc classificationMean(logits,labels: OpenClTensor; op: cint): OpenClTensor =
  let rows = classificationOp(logits,labels,op)
  try:
    result = sumRows(rows)
    requireFinite(result)
  except:
    close(result)
    raise
  finally: close(rows)

proc sparseCrossEntropyLoss*(logits,labels: OpenClTensor): OpenClTensor =
  ## Scalar [1], mean over rows, logits supplied directly (not probabilities).
  classificationMean(logits,labels,1)

proc sparseAccuracy*(logits,labels: OpenClTensor): OpenClTensor =
  ## Scalar [1]. Equal logits select the first/smallest class ID.
  classificationMean(logits,labels,3)
