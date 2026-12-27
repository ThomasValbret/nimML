## Stable FP32/FP64 class-index softmax and cross-entropy from logits.
## SUM loss and unscaled gradient, no one-hot/softmax tensor required.
import std/math
import ../core/[tensor, autograd]
import ./typed_normalization

type
  TypedLogitsLoss*[F] = object
    sumLoss*: F
    samples*: int
    gradient*: TensorOf[F]
  LossSum[F] = object
    total, correction: F

proc log1p(x: float32): float32 {.importc:"log1pf",header:"<math.h>".}
proc log1p(x: float64): float64 {.importc:"log1p",header:"<math.h>".}

func finite[F](x:F):bool {.inline.} = classify(x) notin {fcNan,fcInf,fcNegInf}
proc checked[F](x:F): F {.inline.} =
  if not finite(x): raise newException(TypedNumericalError,"nonfinite typed logits value or loss")
  x
proc add[F](s:var LossSum[F]; x:F) {.inline.} =
  let t=s.total+x
  if abs(s.total)>=abs(x): s.correction+=(s.total-t)+x
  else: s.correction+=(x-t)+s.total
  s.total=t
func value[F](s:LossSum[F]): F {.inline.} = s.total+s.correction

proc validate[F](x:TensorOf[F]) =
  when not (F is float32 or F is float64):
    {.error:"typed logits require FP32 or FP64".}
  checkTensor(x)
  if x.requiresGrad or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0:
    raise newException(TensorError,"raw typed logits require detached nonempty [batch,classes]")

proc rowPeak[F](p:ptr UncheckedArray[F]; start,step,c:int):tuple[peak:F,index:int] =
  result.peak=checked(p[start])
  for j in 1..<c:
    let v=checked(p[start+j*step])
    if v>result.peak: result=(v,j)

proc softmaxLogitsRaw*[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  validate(x)
  result=emptyOf[F](x.shape)
  let n=x.shape[0]; let c=x.shape[1]; let p=x.basePtr; let q=result.basePtr
  for i in 0..<n:
    let start=i*x.strides[0]; let step=x.strides[1]
    let m=rowPeak(p,start,step,c)
    var s:LossSum[F]
    for j in 0..<c:
      let v=exp(p[start+j*step]-m.peak)
      q[i*c+j]=v
      s.add(v)
    let denom=s.value
    for j in 0..<c: q[i*c+j]/=denom

proc crossEntropyLogitsRaw*[F:SomeFloat](x:TensorOf[F]; labels:openArray[int];
    accurateLoss=false):TypedLogitsLoss[F] =
  ## Optionally widen the FP32 row shift, exponentials, log1p and sum.
  ## Gradient arithmetic stays native. No FP64 tensor or second row pass.
  validate(x)
  let n=x.shape[0]; let c=x.shape[1]
  if labels.len!=n: raise newException(ValueError,"typed logits label count mismatch")
  for label in labels:
    if label<0 or label>=c: raise newException(ValueError,"typed logits label out of range")
  result.samples=n
  result.gradient=emptyOf[F](x.shape)
  let p=x.basePtr; let q=result.gradient.basePtr
  var total:LossSum[F]
  var wideTotal:LossSum[float64]
  for i in 0..<n:
    let start=i*x.strides[0]; let step=x.strides[1]
    let m=rowPeak(p,start,step,c); let target=labels[i]
    var rest,other:LossSum[F]
    var wideRest:LossSum[float64]
    for j in 0..<c:
      let e=exp(p[start+j*step]-m.peak)
      q[i*c+j]=e
      if j!=m.index:
        rest.add(e)
        when F is float32:
          if accurateLoss:
            wideRest.add(exp(float64(p[start+j*step])-float64(m.peak)))
      if j!=target: other.add(e)
    let r=rest.value
    let denom=F(1)+r
    # Subtract the max BEFORE adding log(denominator); retain very small loss
    # for correctly classified rows (log1p) and very small target gradients.
    if F is float32 and accurateLoss:
      let gap=float64(m.peak)-float64(p[start+target*step])
      wideTotal.add(checked(gap+log1p(wideRest.value)))
    else:
      total.add(checked((m.peak-p[start+target*step])+log1p(r)))
    for j in 0..<c:
      q[i*c+j]=if j==target: -other.value/denom else: q[i*c+j]/denom
  result.sumLoss=if F is float32 and accurateLoss:checked(F(wideTotal.value))
                 else:checked(total.value)

proc typedCrossEntropy*[F:SomeFloat](x:TensorOf[F]; labels:openArray[int];
    mean = true; accurateLoss=false):TensorOf[F] =
  let r=crossEntropyLogitsRaw(x.detach,labels,accurateLoss)
  let divisor=if mean: F(r.samples) else: F(1)
  result=fullOf[F]([1],r.sumLoss/divisor)
  if isGradEnabled() and x.requiresGrad:
    let grad=r.gradient
    makeOp(result,@[x],proc(g:TensorOf[F]) {.gcsafe.} =
      let scaled=emptyOf[F](grad.shape)
      let s=g.basePtr[0]/divisor
      for i in 0..<grad.numel: scaled.basePtr[i]=checked(s*grad.basePtr[i])
      addGrad(x,scaled))

proc typedSoftmax*[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  result=softmaxLogitsRaw(x.detach)
  if isGradEnabled() and x.requiresGrad:
    # Save an owned cache, not a mutable public output alias.
    let probs=result.to(F)
    makeOp(result,@[x],proc(g:TensorOf[F]) {.gcsafe.} =
      checkTensor(g)
      if g.shape!=probs.shape: raise newException(TensorError,"typed softmax gradient shape mismatch")
      let n=probs.shape[0]; let c=probs.shape[1]
      let dx=emptyOf[F](probs.shape); let p=probs.basePtr; let pg=g.basePtr
      for i in 0..<n:
        var s:LossSum[F]
        for j in 0..<c: s.add(checked(pg[i*g.strides[0]+j*g.strides[1]]*p[i*c+j]))
        for j in 0..<c:
          dx.basePtr[i*c+j]=checked(p[i*c+j]*(pg[i*g.strides[0]+j*g.strides[1]]-s.value))
      addGrad(x,dx))
