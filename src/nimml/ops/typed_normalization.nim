## Explicit same-precision FP32/FP64 LayerNorm and BatchNorm1d.
## Raw forward/VJP plus opt-in native autograd; no legacy Layer changes.
## [batch,feature] views are read directly. Forward caches own their data.
import std/[math, atomics]
import ../backend/precision/ordered_contract
import ../parallel/pool
import ../core/[tensor, autograd]

type
  TypedNumericalError* = object of ValueError
  NormSum[F] = object
    total, correction: F
  NormStats[F] = object
    anchor, scale, center, sigma, denominator, inv: F
    scaledInput: bool
  TypedNormCache*[F] = ref object
    xhat, invStd, gamma: TensorOf[F]
    byFeature, fixedStats: bool
  TypedNormForward*[F] = object
    output*: TensorOf[F]
    cache*: TypedNormCache[F]
  TypedNormGradients*[F] = object
    dx*, dGamma*, dBeta*: TensorOf[F]
  TypedBatchNorm1d*[F] = ref object
    width: int
    epsilon, momentum: F
    mean, variance: TensorOf[F]
    updates: uint64

template requireFloat(F: typedesc) =
  when not (F is float32 or F is float64):
    {.error: "typed normalization requires FP32 or FP64".}

func finite[F](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc failNumber(msg: string) {.noreturn.} =
  raise newException(TypedNumericalError,msg)

proc checkedValue[F](x: F): F {.inline.} =
  if not finite(x): failNumber("nonfinite typed normalization value")
  x

proc add[F](s: var NormSum[F]; x: F) {.inline.} =
  let t = s.total + x
  if abs(s.total) >= abs(x):
    s.correction += (s.total-t)+x
  else:
    s.correction += (x-t)+s.total
  s.total = t

proc value[F](s: NormSum[F]): F {.inline.} = s.total+s.correction

proc raw[F](t: TensorOf[F]) =
  checkTensor(t)
  if t.requiresGrad: raise newException(TensorError,"normalization raw API requires detached tensors")

proc checkInputShape[F](x,gamma,beta: TensorOf[F]; epsilon: F) =
  requireFloat(F)
  raw(x); raw(gamma); raw(beta)
  if x.shape.len != 2 or x.shape[0] <= 0 or x.shape[1] <= 0 or
      gamma.shape != @[x.shape[1]] or beta.shape != gamma.shape:
    raise newException(TensorError,"typed normalization requires [batch,feature], gamma/beta [feature]")
  if not finite(epsilon) or epsilon <= F(0):
    raise newException(ValueError,"typed normalization epsilon must be positive and finite")

proc checkWeights[F](gamma,beta:TensorOf[F]) =
  for j in 0..<gamma.shape[0]:
    discard checkedValue(gamma.basePtr[j*gamma.strides[0]])
    discard checkedValue(beta.basePtr[j*beta.strides[0]])

proc checkInputs[F](x,gamma,beta:TensorOf[F];epsilon:F) =
  checkInputShape(x,gamma,beta,epsilon)
  checkWeights(gamma,beta)

proc coordinate[F](x: F; s: NormStats[F]): F {.inline.} =
  if s.scaledInput: x/s.scale
  else: (x-s.anchor)/s.scale

proc stats[F: SomeFloat](p: ptr UncheckedArray[F]; start, stride, n: int;
                         eps: F): NormStats[F] =
  ## Shift by an actual sample before scaling, preserving small deviations
  ## around a huge offset. Only use scaled raw inputs if subtraction overflows.
  result.anchor = checkedValue(p[start])
  var maxAbs = abs(result.anchor)
  for k in 0..<n:
    let x = checkedValue(p[start+k*stride])
    maxAbs = max(maxAbs,abs(x))
    let d = x-result.anchor
    if finite(d): result.scale = max(result.scale,abs(d))
    else: result.scaledInput = true
  if result.scaledInput: result.scale = maxAbs
  if result.scale == F(0):
    result.scale = F(1)
    result.denominator = sqrt(eps)
    result.inv = F(1)/result.denominator
    return
  var mean: NormSum[F]
  for k in 0..<n: mean.add(coordinate(p[start+k*stride],result))
  result.center = mean.value/F(n)
  var squares: NormSum[F]
  for k in 0..<n:
    let d = coordinate(p[start+k*stride],result)-result.center
    squares.add(d*d)
  result.sigma = checkedValue(result.scale*sqrt(max(F(0),squares.value/F(n))))
  # Hypot avoids forming variance or variance+epsilon prematurely.
  result.denominator = checkedValue(hypot(result.sigma,sqrt(eps)))
  result.inv = checkedValue(F(1)/result.denominator)

proc normalized[F](x: F; s: NormStats[F]): F {.inline.} =
  # In the constant case the scale is artificial: avoid 0*infinity.
  let d = coordinate(x,s)-s.center
  if d == F(0): return F(0)
  checkedValue(d*(s.scale/s.denominator))

proc groupMean[F](s: NormStats[F]): F =
  if s.scaledInput: checkedValue(s.center*s.scale)
  else: checkedValue(s.anchor+s.center*s.scale)

proc newCache[F](x,gamma: TensorOf[F]; byFeature,fixedStats: bool): TypedNormCache[F] =
  let n = if byFeature: x.shape[1] else: x.shape[0]
  TypedNormCache[F](xhat:emptyOf[F](x.shape),invStd:emptyOf[F]([n]),
    gamma:gamma.to(F),byFeature:byFeature,fixedStats:fixedStats)

proc typedLayerNormForward*[F: SomeFloat](x,gamma,beta: TensorOf[F];
    epsilon: F = F(1e-5); capture = true; accurateForward=false;
    preciseSmallRows=true; preferAvx2Norm32=false; extendPreciseNormRows=false): TypedNormForward[F] =
  checkInputShape(x,gamma,beta,epsilon)
  let n=x.shape[0]; let c=x.shape[1]
  let px=x.basePtr; let sx=x.strides[0]; let sc=x.strides[1]
  let pg=gamma.basePtr; let pb=beta.basePtr
  # Validate weights before allocating even on the specialized path.
  # The row-local SIMD kernel has no cross-row state. Admit larger
  # geometries only when explicitly requested, retaining the exact
  # lot66 path as the default control. Pool admission is independent
  # of the SIMD choice; worker closures own disjoint complete rows.
  let optimized=accurateForward and preciseSmallRows
  let vectorRows=optimized and (n<=8 or extendPreciseNormRows)
  let contiguous=vectorRows and sc==1 and gamma.strides[0]==1 and beta.strides[0]==1
  let kernel =
    if accurateForward:
      accurateNormKernel(F is float64,(if contiguous:c else:0),cachedSmall=optimized,
        preferNarrowFp32=optimized and preferAvx2Norm32)
    else:nil
  let checker=if contiguous and c>=16:accurateNormWeightKernel(kernel) else:nil
  if checker==nil:checkWeights(gamma,beta)
  elif checker(pg,pb,int64(c))==0:failNumber("nonfinite typed normalization value")
  result.output=emptyOf[F](x.shape)
  if capture: result.cache=newCache(x,gamma,false,false)
  if accurateForward:
    if kernel!=nil:
      let dst=result.output.basePtr
      let hat=if capture:result.cache.xhat.basePtr else:nil
      let inv=if capture:result.cache.invStd.basePtr else:nil
      let sg=gamma.strides[0];let sb=beta.strides[0]
      let work=float64(n)*float64(c)*8.0
      template runRow(i:int):bool =
        kernel(addr px[i*sx],pg,pb,addr dst[i*c],
          (if hat==nil:nil else:cast[pointer](addr hat[i*c])),
          (if inv==nil:nil else:cast[pointer](addr inv[i])),
          int64(c),int64(sc),int64(sg),int64(sb),float64(epsilon))!=0
      # Independent rows, disjoint outputs. Retain the same admission
      # threshold as parallelForWork, but skip its closure/atomics on small
      # calls (notably a single token). Any failure replays the whole op.
      if optimized and (n==1 or work<65536.0):
        var ok=true
        for i in 0..<n:
          if not runRow(i):
            ok=false
            break
        if ok:return
      else:
        var replay:Atomic[bool]
        parallelForWork(n,work,proc(first,last:int) {.gcsafe.} =
          for i in first..<last:
            if not runRow(i):replay.store(true,moRelaxed))
        if not replay.load(moRelaxed):return
  for i in 0..<n:
    let s=stats(px,i*sx,sc,c,epsilon)
    if capture: result.cache.invStd.basePtr[i]=s.inv
    for j in 0..<c:
      let z=normalized(px[i*sx+j*sc],s)
      if capture: result.cache.xhat.basePtr[i*c+j]=z
      result.output.basePtr[i*c+j]=checkedValue(z*pg[j*gamma.strides[0]]+pb[j*beta.strides[0]])

proc newTypedBatchNorm1d*[F: SomeFloat](features: int; _: typedesc[F];
    epsilon: F = F(1e-5); momentum: F = F(0.1)): TypedBatchNorm1d[F] =
  requireFloat(F)
  if features <= 0 or not finite(epsilon) or epsilon <= F(0) or
      not finite(momentum) or momentum < F(0) or momentum > F(1):
    raise newException(ValueError,"invalid typed BatchNorm1d configuration")
  TypedBatchNorm1d[F](width:features,epsilon:epsilon,momentum:momentum,
    mean:zerosOf[F]([features]),variance:onesOf[F]([features]))

proc runningStats*[F: SomeFloat](state: TypedBatchNorm1d[F]):
    tuple[mean,variance: TensorOf[F], updates: uint64] =
  if state == nil: raise newException(ValueError,"nil typed BatchNorm1d state")
  (state.mean.to(F),state.variance.to(F),state.updates)

proc typedBatchNormForward*[F: SomeFloat](state: TypedBatchNorm1d[F];
    x,gamma,beta: TensorOf[F]; training = true; capture = true): TypedNormForward[F] =
  if state == nil: raise newException(ValueError,"nil typed BatchNorm1d state")
  checkInputs(x,gamma,beta,state.epsilon)
  let n=x.shape[0]; let c=x.shape[1]
  if c != state.width or (training and n < 2):
    raise newException(ValueError,"typed BatchNorm1d needs matching features and >=2 rows in training")
  if training and state.updates == high(uint64):
    raise newException(ValueError,"typed BatchNorm1d update count overflow")
  let px=x.basePtr; let sx=x.strides[0]; let sc=x.strides[1]
  let pg=gamma.basePtr; let pb=beta.basePtr
  result.output=emptyOf[F](x.shape)
  if capture: result.cache=newCache(x,gamma,true,not training)
  # Stage state in feature-sized buffers. Publish only after every channel,
  # including affine output, has passed validation. Eval never mutates state.
  let nextMean = if training: emptyOf[F]([c]) else: nil
  let nextVar = if training: emptyOf[F]([c]) else: nil
  for j in 0..<c:
    var s: NormStats[F]
    if training:
      s=stats(px,j*sc,sx,n,state.epsilon)
      let mu=groupMean(s)
      # Match PyTorch semantics: population variance for normalization;
      # unbiased variance for the exponentially averaged running statistic.
      let sd=checkedValue(s.sigma*sqrt(F(n)/F(n-1)))
      let v=checkedValue(sd*sd)
      let mom=state.momentum
      nextMean.basePtr[j]=checkedValue((F(1)-mom)*state.mean.basePtr[j]+mom*mu)
      nextVar.basePtr[j]=checkedValue((F(1)-mom)*state.variance.basePtr[j]+mom*v)
    else:
      s.anchor=state.mean.basePtr[j]
      s.denominator=hypot(sqrt(state.variance.basePtr[j]),sqrt(state.epsilon))
      s.inv=checkedValue(F(1)/s.denominator)
    if capture: result.cache.invStd.basePtr[j]=s.inv
    for i in 0..<n:
      let xval=checkedValue(px[i*sx+j*sc])
      var z: F
      if training: z=normalized(xval,s)
      else:
        let d=xval-s.anchor
        z=checkedValue(if finite(d): d/s.denominator else: xval/s.denominator-s.anchor/s.denominator)
      if capture: result.cache.xhat.basePtr[i*c+j]=z
      result.output.basePtr[i*c+j]=checkedValue(z*pg[j*gamma.strides[0]]+pb[j*beta.strides[0]])
  if training:
    state.mean=nextMean
    state.variance=nextVar
    inc state.updates

proc typedNormBackward*[F: SomeFloat](cache: TypedNormCache[F];
    upstream: TensorOf[F]): TypedNormGradients[F] =
  requireFloat(F)
  raw(upstream)
  if cache == nil or cache.xhat == nil or cache.gamma == nil or cache.invStd == nil or
      upstream.shape != cache.xhat.shape:
    raise newException(TensorError,"typed normalization backward cache/shape mismatch")
  let n=upstream.shape[0]; let c=upstream.shape[1]
  let pg=upstream.basePtr; let s0=upstream.strides[0]; let s1=upstream.strides[1]
  let ph=cache.xhat.basePtr; let gamma=cache.gamma.basePtr
  let groups=if cache.byFeature: c else: n
  let width=if cache.byFeature: n else: c
  result.dx=emptyOf[F](upstream.shape)
  result.dGamma=emptyOf[F]([c]); result.dBeta=emptyOf[F]([c])
  var dgamma=newSeq[NormSum[F]](c); var dbeta=newSeq[NormSum[F]](c)
  for group in 0..<groups:
    var hsum, hxsum: NormSum[F]
    for k in 0..<width:
      let i=if cache.byFeature: k else: group
      let j=if cache.byFeature: group else: k
      let dy=checkedValue(pg[i*s0+j*s1])
      let xh=ph[i*c+j]
      dgamma[j].add(checkedValue(dy*xh)); dbeta[j].add(dy)
      if not cache.fixedStats:
        let h=checkedValue(dy*gamma[j])
        hsum.add(h)
        hxsum.add(h*xh)
    var mh=hsum.value/F(width)
    var mhx=hxsum.value/F(width)
    if not cache.fixedStats and (not finite(mh) or not finite(mhx)):
      # A finite mean may survive overflow of an unscaled sum. Divide terms
      # only on this rare replay; dividing first would lose subnormal
      # equal adjoints and break the constant-shift null direction.
      hsum=NormSum[F](); hxsum=NormSum[F]()
      for k in 0..<width:
        let i=if cache.byFeature: k else: group
        let j=if cache.byFeature: group else: k
        let h=checkedValue(pg[i*s0+j*s1]*gamma[j])/F(width)
        hsum.add(h); hxsum.add(h*ph[i*c+j])
      mh=checkedValue(hsum.value); mhx=checkedValue(hxsum.value)
    let inv=cache.invStd.basePtr[group]
    for k in 0..<width:
      let i=if cache.byFeature: k else: group
      let j=if cache.byFeature: group else: k
      let h=checkedValue(pg[i*s0+j*s1]*gamma[j])
      result.dx.basePtr[i*c+j]=checkedValue(
        (if cache.fixedStats: h else: h-mh-ph[i*c+j]*mhx)*inv)
  for j in 0..<c:
    result.dGamma.basePtr[j]=checkedValue(dgamma[j].value)
    result.dBeta.basePtr[j]=checkedValue(dbeta[j].value)

proc normFma(a,b,c:float64):float64 {.importc:"fma",header:"<math.h>",raises:[],gcsafe.}
proc normProduct(a,b:float64):float64 {.inline.} =
  var rounded {.volatile.}:float64=a*b
  rounded

proc addProduct(s:var NormSum[float64];a,b:float64) {.inline.} =
  let prod=normProduct(a,b)
  s.add(prod)
  s.add(normFma(a,b,-prod))

proc dividedMean(s:NormSum[float64];n:float64):tuple[hi,lo:float64] {.inline.} =
  # Avoid rounding total+correction before division. FMA recovers the
  # division residual of the high component, including non-power-of-two n.
  result.hi=s.total/n
  result.lo=(normFma(-result.hi,n,s.total)+s.correction)/n

proc typedNormBackwardAccurate*[F:SomeFloat](cache:TypedNormCache[F];
    upstream:TensorOf[F];residualProjection:static bool=false):TypedNormGradients[F] =
  ## Same cached forward and output dtype. Full FP64 working arithmetic
  ## for FP32, and explicit product residuals for FP64. Only O(features)
  ## working state, never a promoted activation tensor. Exceptional
  ## intermediate overflow replays the established normalization VJP.
  ## residualProjection retains the low quotient and projection components.
  ## It is deliberately opt-in: improved local projection does not guarantee
  ## improved end-to-end error after inherited forward rounding.
  requireFloat(F)
  raw(upstream)
  if cache==nil or cache.xhat==nil or cache.gamma==nil or cache.invStd==nil or
      upstream.shape!=cache.xhat.shape:
    raise newException(TensorError,"typed normalization backward cache/shape mismatch")
  let n=upstream.shape[0];let c=upstream.shape[1]
  let pg=upstream.basePtr;let s0=upstream.strides[0];let s1=upstream.strides[1]
  let ph=cache.xhat.basePtr;let gamma=cache.gamma.basePtr
  let groups=if cache.byFeature:c else:n
  let width=if cache.byFeature:n else:c
  result.dx=emptyOf[F](upstream.shape)
  result.dGamma=emptyOf[F]([c]);result.dBeta=emptyOf[F]([c])
  var dgamma=newSeq[NormSum[float64]](c);var dbeta=newSeq[NormSum[float64]](c)
  for group in 0..<groups:
    var hsum,hxsum:NormSum[float64]
    for k in 0..<width:
      let i=if cache.byFeature:k else:group
      let j=if cache.byFeature:group else:k
      let dy=float64(checkedValue(pg[i*s0+j*s1]))
      let xh=float64(ph[i*c+j]);let ga=float64(gamma[j])
      dgamma[j].addProduct(dy,xh);dbeta[j].add(dy)
      if not cache.fixedStats:
        let h=normProduct(dy,ga)
        let he=normFma(dy,ga,-h)
        hsum.add(h);hsum.add(he)
        hxsum.addProduct(h,xh);hxsum.addProduct(he,xh)
    when residualProjection:
      let mh=dividedMean(hsum,float64(width))
      let mhx=dividedMean(hxsum,float64(width))
      let meansFinite=finite(mh.hi) and finite(mh.lo) and finite(mhx.hi) and finite(mhx.lo)
    else:
      let mh=hsum.value/float64(width)
      let mhx=hxsum.value/float64(width)
      let meansFinite=finite(mh) and finite(mhx)
    if not meansFinite:
      result=TypedNormGradients[F]()
      return typedNormBackward(cache,upstream)
    let inv=float64(cache.invStd.basePtr[group])
    for k in 0..<width:
      let i=if cache.byFeature:k else:group
      let j=if cache.byFeature:group else:k
      let dy=float64(pg[i*s0+j*s1]);let ga=float64(gamma[j])
      let h=normProduct(dy,ga)
      var dx:float64
      if cache.fixedStats:
        when residualProjection:
          var product:NormSum[float64]
          product.addProduct(h,inv)
          product.addProduct(normFma(dy,ga,-h),inv)
          dx=product.value
        else:dx=normFma(normFma(dy,ga,-h),inv,h*inv)
      else:
        var center:NormSum[float64]
        center.add(h);center.add(normFma(dy,ga,-h))
        when residualProjection:
          center.add(-mh.hi);center.add(-mh.lo)
          center.addProduct(-float64(ph[i*c+j]),mhx.hi)
          center.addProduct(-float64(ph[i*c+j]),mhx.lo)
          var product:NormSum[float64]
          product.addProduct(center.total,inv)
          product.addProduct(center.correction,inv)
          dx=product.value
        else:
          center.add(-mh);center.addProduct(-float64(ph[i*c+j]),mhx)
          dx=center.value*inv
      let d=F(dx)
      if not finite(d):
        result=TypedNormGradients[F]()
        return typedNormBackward(cache,upstream)
      result.dx.basePtr[i*c+j]=d
  for j in 0..<c:
    let dg=F(dgamma[j].value);let db=F(dbeta[j].value)
    if not finite(dg) or not finite(db):
      result=TypedNormGradients[F]()
      return typedNormBackward(cache,upstream)
    result.dGamma.basePtr[j]=dg;result.dBeta.basePtr[j]=db

proc attachNorm[F: SomeFloat](r: TypedNormForward[F]; x,gamma,beta: TensorOf[F]) =
  let cache=r.cache
  makeOp(r.output,@[x,gamma,beta],proc(g: TensorOf[F]) {.gcsafe.} =
    let d=typedNormBackward(cache,g.detach)
    addGrad(x,d.dx); addGrad(gamma,d.dGamma); addGrad(beta,d.dBeta))

proc typedLayerNorm*[F: SomeFloat](x,gamma,beta: TensorOf[F];
    epsilon: F = F(1e-5); accurateForward=false): TensorOf[F] =
  checkTensor(x); checkTensor(gamma); checkTensor(beta)
  let track=isGradEnabled() and (x.requiresGrad or gamma.requiresGrad or beta.requiresGrad)
  let r=typedLayerNormForward(x.detach,gamma.detach,beta.detach,epsilon,track,accurateForward)
  if track: attachNorm(r,x,gamma,beta)
  r.output

proc typedBatchNorm*[F: SomeFloat](state: TypedBatchNorm1d[F];
    x,gamma,beta: TensorOf[F]; training = true): TensorOf[F] =
  checkTensor(x); checkTensor(gamma); checkTensor(beta)
  let track=isGradEnabled() and (x.requiresGrad or gamma.requiresGrad or beta.requiresGrad)
  let r=typedBatchNormForward(state,x.detach,gamma.detach,beta.detach,training,track)
  if track: attachNorm(r,x,gamma,beta)
  r.output


when defined(nimmlOperatorTrace):
  proc normTraceInputs*[F:SomeFloat](cache:TypedNormCache[F]):seq[TensorOf[F]] =
    ## Diagnostic-only owned copies. Transformer uses row layer norm.
    doAssert not cache.byFeature and not cache.fixedStats
    @[cache.xhat.to(F),cache.invStd.to(F),cache.gamma.to(F)]
