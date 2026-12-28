## Opt-in pre-norm Transformer/decoder LM, strict FP32 or FP64.
## Synchronous scoped parameter reads; deterministic manual VJP and paged inference.
## The legacy Layer/LanguageModelLayer/GenerationSession APIs are unchanged.
import std/[math, tables, json, algorithm]
import ../core/[tensor, dtype, token_ids, autograd]
import ../ops/[typed_reduce, typed_normalization, typed_attention, typed_logits]
import ../backend/precision/ordered_attention
export TypedGemvPolicy
import ../optim/typed_optimizer
import ../data/rng
import ../parallel/pool

when defined(nimmlOperatorTrace64):
  static:doAssert defined(nimmlOperatorTrace63),"lot64 stage trace requires lot63 operator trace"
when defined(nimmlOperatorTrace63):
  static:doAssert defined(nimmlOperatorTrace),"extended operator trace requires nimmlOperatorTrace"

type
  TypedFfnActivation* = enum tfaRelu, tfaGelu
  TypedGradientProducts* = enum tgpRounded, tgpAccurate, tgpAffineOnly, tgpNormOnly,
    tgpNormResidual, tgpAccurateResidual # append only: checkpoint ordinals stable
  TypedTransformerConfig* = object
    d*, heads*, kvHeads*, hidden*: int
    causal*: bool
    window*: int
    epsilon*, ropeBase*: float64  ## ropeBase=0 disables RoPE
    activation*: TypedFfnActivation
    gradientAccumulation*:TypedGradientAccumulation
    gradientProducts*:TypedGradientProducts ## affine and normalization VJP; no forward change
    attentionBackwardTuning*:TypedAttentionBackwardTuning ## opt-in two-arm anchor available
    legacyPreciseNormKernel*:bool ## compare/replay the pre-lot65 precise execution path
    preferAvx2Norm32*:bool ## opt-in narrow SIMD for eligible precise FP32 norms, auto backend only
    extendPreciseNormRows*:bool ## opt-in row-local SIMD beyond eight rows
    accurateForwardNorm*:bool ## opt-in row-local precise forward LayerNorm
    accurateForwardNormSite*:int ## 0=all, 1..2*blocks in execution order; LM final=2*blocks+1
    accurateLoss*:bool ## FP32 loss in FP64, preserving the original logit adjoints
    forwardGemv*:TypedGemvPolicy ## one-row affine execution only; no VJP policy change
    accurateForwardAffine*:bool ## opt-in product-residual contractions in forward; bias add unchanged
  TypedAffineSpec* = object
    weight*, bias*: TypedParameter ## bias optional
  TypedNormSpec* = object
    gamma*, beta*: TypedParameter
  TypedTransformerBlockSpec* = object
    norm1*, norm2*: TypedNormSpec
    q*, k*, v*, outProj*, ffIn*, ffOut*: TypedAffineSpec
  Affine = object
    w,b: int
    transpose: bool
  Norm = object
    gamma,beta:int
  BlockSpec = object
    n1,n2:Norm
    q,k,v,o,up,down:Affine
  TypedTransformer*[F] = ref object
    cfg:TypedTransformerConfig
    owners:seq[TypedParameter]
    blocks:seq[BlockSpec]
  TypedLanguageModel*[F] = ref object
    body:TypedTransformer[F]
    embedding:int
    finalNorm:Norm
    head:Affine
    vocab, maxTokens:int
  BlockTape[F] = object
    n1,n2:TypedNormCache[F]
    attention:TypedAttentionCache[F]
    a,merged,h,pre,act:TensorOf[F]
  TypedTransformerGradResult*[F] = object
    accepted*:bool
    output*,inputGradient*:TensorOf[F]
  TypedBiasAdjoint*[F] = object
    key*:string
    upstream*:TensorOf[F] ## owned snapshot, opt-in diagnostic only
  TypedOperatorAdjoint*[F] = object
    key*,kind*:string
    inputs*,outputs*:seq[TensorOf[F]]
  TypedLanguageBatch*[F] = object
    accepted*:bool
    sumLoss*:F
    tokens*:int
    logits*:TensorOf[F]
    biasAdjoints*:seq[TypedBiasAdjoint[F]] ## empty unless requested
    when defined(nimmlOperatorTrace):
      operatorAdjoints*:seq[TypedOperatorAdjoint[F]]
  TypedLanguageTrainResult*[F] = object
    batch*:TypedLanguageBatch[F]
    update*:TypedStepResult
  TypedLanguageSampling* = object
    temperature*:float64 ## zero = greedy; ties select lowest id
    topK*:int           ## 0 = all
    topP*:float64       ## (0,1], shortest probability prefix
  TypedGenerationStats* = object
    tokens*,capacity*,pages*,allocatedBytes*,reservedBytes*:int
    finished*:bool
  TypedGenerationSession*[F] = ref object
    model:TypedLanguageModel[F]
    caches:seq[TypedKvCache[F]]
    revisions:seq[uint64]
    history:seq[TokenId]
    capacity,pageSize,budget,eos:int
    prefillThreads,decodeThreads:int
    sampling:TypedLanguageSampling
    random:Rng
    last:TensorOf[F]
    finished:bool

# Diagnostic only. Times are initiating-thread wall time, including
# synchronous worker completion, not summed worker CPU time. Leaf stages
# partition successful model work; affine internals and enclosing scopes
# are separate nested views, never added to the leaf total. No clock,
# counter or branch is emitted in ordinary builds.
when defined(nimmlForwardProfile):
  import std/[monotimes,times]
  import ../backend/dispatch
  import ../backend/precision/ordered_contract
  static:doAssert not defined(nimmlOperatorTrace),"forward profile must not include operator-trace contractions"
  type
    TypedForwardPhase* = enum
      pfEmbedding, pfNorm, pfQkv, pfRope, pfCacheAppend, pfAttention,
      pfMerge, pfOut, pfResidual, pfFfIn, pfActivation, pfFfOut, pfHead,
      pfMatmul, pfBias, pfFinite, pfModel, pfReadScope
    TypedForwardSample* = object
      calls*, nanoseconds*:int64
      nativeCalls*, nativeCells*, scalarCells*, replayedCells*, tileTasks*, blockedCells*:int64
      kv64Cells*,tuningCalls*,settledCalls*:int64
      isaCalls*:array[CpuIsa,int64]
  const TypedForwardAffinePhases* = {pfQkv,pfOut,pfFfIn,pfFfOut,pfHead}
  var forwardProfile {.threadvar.}:array[TypedForwardPhase,TypedForwardSample]
  proc resetTypedForwardProfile*() =
    forwardProfile=default(typeof(forwardProfile))
  proc lastTypedForwardProfile*():array[TypedForwardPhase,TypedForwardSample] =
    forwardProfile
  proc recordForwardPhase(phase:TypedForwardPhase;started:MonoTime) {.inline.} =
    inc forwardProfile[phase].calls
    forwardProfile[phase].nanoseconds+=(getMonoTime()-started).inNanoseconds
    # A parent affine phase contains exactly one raw contraction; bias and
    # finite checks do not replace its TLS receipt. Read it only after the
    # parent timer, never double-count it in the nested pfMatmul stage.
    if phase in TypedForwardAffinePhases:
      let receipt=lastTypedContractionStats()
      inc forwardProfile[phase].isaCalls[receipt.isa]
      if receipt.nativeCells>0:inc forwardProfile[phase].nativeCalls
      inc forwardProfile[phase].nativeCells,int64(receipt.nativeCells)
      inc forwardProfile[phase].scalarCells,int64(receipt.scalarCells)
      inc forwardProfile[phase].replayedCells,int64(receipt.replayedCells)
      inc forwardProfile[phase].tileTasks,int64(receipt.tileTasks)
      inc forwardProfile[phase].blockedCells,int64(receipt.blockedCells)
      inc forwardProfile[phase].kv64Cells,int64(receipt.kv64Cells)
      if receipt.scheduling.phase in {otpWarmup,otpSample}:inc forwardProfile[phase].tuningCalls
      if receipt.scheduling.phase==otpSettled:inc forwardProfile[phase].settledCalls

template profileValue(phase,expression:untyped):untyped =
  when defined(nimmlForwardProfile):
    block:
      let started=getMonoTime()
      let value=expression
      recordForwardPhase(phase,started)
      value
  else:
    expression

template profileVoid(phase,body:untyped) =
  when defined(nimmlForwardProfile):
    block:
      let started=getMonoTime()
      body
      recordForwardPhase(phase,started)
  else:
    body

proc invalid(msg:string) {.noreturn.} = raise newException(ValueError,msg)
proc numeric(msg:string) {.noreturn.} = raise newException(TypedNumericalError,msg)
func finite[F:SomeFloat](x:F):bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc typedTransformerConfig*(d,heads,hidden:int; kvHeads=0; causal=true;
    window=0; epsilon=1e-5; ropeBase=10000.0;
    activation=tfaGelu;gradientAccumulation=tgaCompensated;gradientProducts=tgpRounded;
    accurateForwardAffine=false;accurateForwardNorm=false;accurateForwardNormSite=0;attentionBackwardTuning=tbtAdaptive;legacyPreciseNormKernel=false;preferAvx2Norm32=false;extendPreciseNormRows=false;
    forwardGemv=tgvLegacy; accurateLoss=false):TypedTransformerConfig =
  TypedTransformerConfig(d:d,heads:heads,kvHeads:(if kvHeads==0:heads else:kvHeads),
    hidden:hidden,causal:causal,window:window,epsilon:epsilon,ropeBase:ropeBase,
    activation:activation,gradientAccumulation:gradientAccumulation,gradientProducts:gradientProducts,
    accurateForwardAffine:accurateForwardAffine,accurateForwardNorm:accurateForwardNorm,accurateForwardNormSite:accurateForwardNormSite,attentionBackwardTuning:attentionBackwardTuning,legacyPreciseNormKernel:legacyPreciseNormKernel,preferAvx2Norm32:preferAvx2Norm32,extendPreciseNormRows:extendPreciseNormRows,
    forwardGemv:forwardGemv,accurateLoss:accurateLoss)

proc checkedConfig[F:SomeFloat](c:TypedTransformerConfig; _:typedesc[F]) =
  when not (F is float32 or F is float64):
    {.error:"typed Transformer requires FP32 or FP64".}
  if c.accurateForwardNormSite<0 or (c.accurateForwardNormSite!=0 and not c.accurateForwardNorm):
    invalid("invalid typed Transformer precise normalization site")
  if c.d<=0 or c.heads<=0 or c.kvHeads<=0 or c.hidden<=0 or
      c.d mod c.heads!=0 or c.heads mod c.kvHeads!=0 or c.window<0 or
      (not c.causal and c.window!=0):
    invalid("invalid typed Transformer geometry/mask")
  if not finite(F(c.epsilon)) or F(c.epsilon)<=F(0) or
      not finite(F(c.ropeBase)) or c.ropeBase<0 or
      (c.ropeBase!=0 and (F(c.ropeBase)<=F(1) or (c.d div c.heads) mod 2!=0)):
    invalid("invalid typed Transformer normalization/RoPE")

proc typedAffine*(weight:TypedParameter; bias:TypedParameter=nil):TypedAffineSpec =
  TypedAffineSpec(weight:weight,bias:bias)
proc typedNorm*(gamma,beta:TypedParameter):TypedNormSpec =
  TypedNormSpec(gamma:gamma,beta:beta)

proc register[F:SomeFloat](m:TypedTransformer[F]; p:TypedParameter;
    shape:openArray[int]):int =
  if not strictParameter(p,F) or p.parameterShape != @shape:
    invalid("typed Transformer parameter dtype or shape mismatch")
  for i,owner in m.owners:
    if owner.stableKey==p.stableKey:
      if owner!=p: invalid("distinct typed owners share key")
      return i
  result=m.owners.len
  m.owners.add(p)

proc bindAffine[F:SomeFloat](m:TypedTransformer[F]; s:TypedAffineSpec;
    ni,no:int; transposed=false):Affine =
  result.w=register(m,s.weight,(if transposed: @[no,ni] else: @[ni,no]))
  result.b=if s.bias==nil: -1 else: register(m,s.bias,[no])
  result.transpose=transposed

proc bindNorm[F:SomeFloat](m:TypedTransformer[F]; s:TypedNormSpec):Norm =
  Norm(gamma:register(m,s.gamma,[m.cfg.d]),beta:register(m,s.beta,[m.cfg.d]))

proc newTypedTransformerImpl[F:SomeFloat](cfg:TypedTransformerConfig;
    blocks:openArray[TypedTransformerBlockSpec]; _:typedesc[F];hasFinal:bool):TypedTransformer[F] =
  checkedConfig(cfg,F)
  if blocks.len==0: invalid("empty typed Transformer")
  if cfg.accurateForwardNormSite>2*blocks.len+ord(hasFinal):invalid("precise normalization site out of range")
  result=TypedTransformer[F](cfg:cfg)
  let kvWidth=cfg.kvHeads*(cfg.d div cfg.heads)
  for s in blocks:
    result.blocks.add(BlockSpec(n1:bindNorm(result,s.norm1),n2:bindNorm(result,s.norm2),
      q:bindAffine(result,s.q,cfg.d,cfg.d),k:bindAffine(result,s.k,cfg.d,kvWidth),
      v:bindAffine(result,s.v,cfg.d,kvWidth),o:bindAffine(result,s.outProj,cfg.d,cfg.d),
      up:bindAffine(result,s.ffIn,cfg.d,cfg.hidden),
      down:bindAffine(result,s.ffOut,cfg.hidden,cfg.d)))

proc newTypedTransformer*[F:SomeFloat](cfg:TypedTransformerConfig;
    blocks:openArray[TypedTransformerBlockSpec]; _:typedesc[F]):TypedTransformer[F] =
  newTypedTransformerImpl(cfg,blocks,F,false)

proc newTypedLanguageModel*[F:SomeFloat](cfg:TypedTransformerConfig; maxTokens:int;
    embedding:TypedParameter; blocks:openArray[TypedTransformerBlockSpec];
    finalNorm:TypedNormSpec; head:TypedAffineSpec; _:typedesc[F];
    tieEmbeddings=false):TypedLanguageModel[F] =
  if not cfg.causal or maxTokens<=0 or embedding==nil:
    invalid("typed LM requires causal attention, embedding and positive capacity")
  let shape=embedding.parameterShape
  if shape.len!=2 or shape[0]<=0 or shape[0]>MaxTokenVocab:
    invalid("typed LM embedding shape")
  let m=newTypedTransformerImpl(cfg,blocks,F,true)
  let emb=register(m,embedding,[shape[0],cfg.d])
  let norm=bindNorm(m,finalNorm)
  var h=head
  if tieEmbeddings:
    if h.weight!=nil and h.weight!=embedding: invalid("tied LM head must use the embedding owner")
    h.weight=embedding
  let proj=bindAffine(m,h,cfg.d,shape[0],tieEmbeddings)
  TypedLanguageModel[F](body:m,embedding:emb,finalNorm:norm,head:proj,
    vocab:shape[0],maxTokens:maxTokens)

proc parameters*[F](m:TypedTransformer[F]):seq[TypedParameter] =
  if m==nil: invalid("nil typed Transformer")
  @(m.owners)
proc parameters*[F](m:TypedLanguageModel[F]):seq[TypedParameter] =
  if m==nil: invalid("nil typed LM")
  m.body.parameters
proc config*[F](m:TypedTransformer[F]):TypedTransformerConfig = m.cfg
proc config*[F](m:TypedLanguageModel[F]):TypedTransformerConfig = m.body.cfg
proc vocabularySize*[F](m:TypedLanguageModel[F]):int = m.vocab
proc contextCapacity*[F](m:TypedLanguageModel[F]):int = m.maxTokens

proc ensureFinite[F:SomeFloat](t:TensorOf[F]) =
  checkTensor(t)
  if t.isContiguous:
    for i in 0..<t.numel:
      if not finite(t.basePtr[i]): numeric("nonfinite typed Transformer tensor")
  else:
    var cursor=newTensorReadCursor(t)
    for i in 0..<t.numel:
      if not finite(nextTensorValue(cursor)): numeric("nonfinite typed Transformer tensor")

proc flatten[F:SomeFloat](x:TensorOf[F]; width:int):TensorOf[F] =
  checkTensor(x)
  if x.shape.len!=3 or x.shape[0]<=0 or x.shape[1]<=0 or x.shape[2]!=width:
    invalid("expected [batch,token,feature]")
  let t=if x.isContiguous: x.detach else: x.to(F)
  t.reshape([x.shape[0]*x.shape[1],width])

proc residual[F:SomeFloat](a,b:TensorOf[F]):TensorOf[F] =
  if a.shape!=b.shape: invalid("typed residual geometry")
  result=emptyOf[F](a.shape)
  for i in 0..<result.numel:
    result.basePtr[i]=a.basePtr[i]+b.basePtr[i]
  ensureFinite(result)

proc affine[F:SomeFloat](m:TypedTransformer[F];r:seq[TypedRead[F]]; s:Affine;x:TensorOf[F];
    operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):TensorOf[F] =
  result=profileValue(pfMatmul,readParameterMatmul(r[s.w],x,s.transpose,accurateProducts=m.cfg.accurateForwardAffine,gemv=m.cfg.forwardGemv))
  if s.b>=0:
    profileVoid(pfBias):
      addParameterBias(r[s.b],result)
  profileVoid(pfFinite):
    ensureFinite(result)
  when defined(nimmlOperatorTrace63):
    if operatorTrace!=nil:
      let weight=m.owners[s.w].valueAs(F)
      let w=if s.transpose:unsafeTranspose(weight).to(F) else:weight
      let bias=if s.b>=0:m.owners[s.b].valueAs(F) else:zerosOf[F]([w.shape[1]])
      let alternative=if m.cfg.accurateForwardAffine:result.to(F)
                      else:readParameterMatmul(r[s.w],x,s.transpose,accurateProducts=true)
      if s.b>=0 and not m.cfg.accurateForwardAffine:addParameterBias(r[s.b],alternative)
      ensureFinite(alternative)
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.w].stableKey,kind:"affineForward",
        inputs: @[x.to(F),w,bias],outputs: @[result.to(F),alternative]))

proc normFw[F:SomeFloat](m:TypedTransformer[F]; s:Norm;x:TensorOf[F];
    capture:bool;site:int;operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):TypedNormForward[F] =
  # Small feature vectors only; no copies of dense weight matrices.
  let gamma=m.owners[s.gamma].valueAs(F);let beta=m.owners[s.beta].valueAs(F)
  result=typedLayerNormForward(x,gamma,beta,F(m.cfg.epsilon),capture,
    m.cfg.accurateForwardNorm and (m.cfg.accurateForwardNormSite==0 or m.cfg.accurateForwardNormSite==site),
    not m.cfg.legacyPreciseNormKernel,m.cfg.preferAvx2Norm32,m.cfg.extendPreciseNormRows)
  when defined(nimmlOperatorTrace63):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.gamma].stableKey,kind:"normForward",
        inputs: @[x.to(F),gamma,beta,fullOf[F]([1],F(m.cfg.epsilon))],
        outputs: @[result.output.to(F)]))

proc headView[F:SomeFloat](x:TensorOf[F]; b,t,h,d:int):TensorOf[F] =
  # The affine output is token-major; expose [B,H,T,D] without copying.
  unsafeTensorOf(x.unsafeStorage,[b,h,t,d],[t*h*d,d,h*d,1],x.offset,x.device)

proc mergeHeads[F:SomeFloat](x:TensorOf[F]):TensorOf[F] =
  let b=x.shape[0]; let h=x.shape[1]; let t=x.shape[2]; let d=x.shape[3]
  result=emptyOf[F]([b*t,h*d])
  for i in 0..<b:
    for j in 0..<t:
      for k in 0..<h:
        let src=i*x.strides[0]+k*x.strides[1]+j*x.strides[2]
        let dst=((i*t+j)*h+k)*d
        if x.strides[3]==1:
          copyMem(addr result.basePtr[dst],addr x.basePtr[src],d*sizeof(F))
        else:
          for z in 0..<d: result.basePtr[dst+z]=x.basePtr[src+z*x.strides[3]]

proc rotate[F:SomeFloat](x:TensorOf[F]; b,t,heads,width,start:int;
    base:F; reverse=false;coefficients:TensorOf[F]=nil) =
  # Interleaved rotary pairs. Angles and both products have the tensor dtype.
  if base==F(0): return
  var freq=newSeq[F](width div 2)
  for p in 0..<freq.len: freq[p]=pow(base,-F(2*p)/F(width))
  for j in 0..<t:
    for p in 0..<freq.len:
      let angle=F(start+j)*freq[p]
      let c=cos(angle)
      let s=if reverse: -sin(angle) else: sin(angle)
      when defined(nimmlOperatorTrace63):
        if coefficients!=nil:
          let pos=(j*(width div 2)+p)*2
          coefficients.basePtr[pos]=c;coefficients.basePtr[pos+1]=s
      for i in 0..<b:
        for h in 0..<heads:
          let k=((i*t+j)*heads+h)*width+2*p
          let a=x.basePtr[k]; let z=x.basePtr[k+1]
          x.basePtr[k]=a*c-z*s
          x.basePtr[k+1]=a*s+z*c
  ensureFinite(x)

template ropeTraceKey(m,s:untyped):string =
  when defined(nimmlOperatorTrace63):m.owners[s.w].stableKey
  else:""

proc rotateObserved[F:SomeFloat](x:TensorOf[F];b,t,heads,width,start:int;
    base:F;reverse:bool;key:string;operatorTrace:ptr seq[TypedOperatorAdjoint[F]]) =
  when defined(nimmlOperatorTrace63):
    if operatorTrace!=nil:
      let original=x.to(F)
      # A zero base is an exact identity, also for odd head widths.
      let meta=fullOf[F]([1],base)
      if base==F(0):
        operatorTrace[].add(TypedOperatorAdjoint[F](key:key,
          kind:(if reverse:"ropeBackward" else:"ropeForward"),
          inputs: @[original,meta],outputs: @[x.to(F)]))
      else:
        let coeff=emptyOf[F]([t,width div 2,2])
        rotate(x,b,t,heads,width,start,base,reverse,coeff)
        operatorTrace[].add(TypedOperatorAdjoint[F](key:key,
          kind:(if reverse:"ropeBackward" else:"ropeForward"),
          inputs: @[original,meta,coeff,fullOf[F]([1],F(start))],
          outputs: @[x.to(F)]))
      return
  rotate(x,b,t,heads,width,start,base,reverse)

proc activate[F:SomeFloat](x:TensorOf[F]; mode:TypedFfnActivation):TensorOf[F] =
  result=emptyOf[F](x.shape)
  for i in 0..<x.numel:
    let v=x.basePtr[i]
    case mode
    of tfaRelu: result.basePtr[i]=max(F(0),v)
    of tfaGelu:
      # tanh GELU, saturating branch avoids v^3 overflow.
      if v>=F(20): result.basePtr[i]=v
      elif v<=F(-20): result.basePtr[i]=F(0)
      else:
        let u=F(0.79788456080286535588)*(v+F(0.044715)*v*v*v)
        result.basePtr[i]=F(0.5)*v*(F(1)+tanh(u))
  ensureFinite(result)

proc activationVjp[F:SomeFloat](g,x:TensorOf[F]; mode:TypedFfnActivation):TensorOf[F] =
  result=emptyOf[F](g.shape)
  for i in 0..<g.numel:
    let v=x.basePtr[i]
    var f:F
    case mode
    of tfaRelu: f=if v>F(0):F(1) else:F(0)
    of tfaGelu:
      if v>=F(20): f=F(1)
      elif v<=F(-20): f=F(0)
      else:
        let z=tanh(F(0.79788456080286535588)*(v+F(0.044715)*v*v*v))
        f=F(0.5)*(F(1)+z)+F(0.5)*v*(F(1)-z*z)*F(0.79788456080286535588)*
          (F(1)+F(3)*F(0.044715)*v*v)
    result.basePtr[i]=g.basePtr[i]*f
  ensureFinite(result)

proc blockFw[F:SomeFloat](m:TypedTransformer[F]; s:BlockSpec;r:seq[TypedRead[F]];
    x:TensorOf[F]; b,t,start:int; capture:bool; blockIndex:int;cache:TypedKvCache[F]=nil;operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):
    tuple[y:TensorOf[F],tape:BlockTape[F]] =
  let c=m.cfg; let dh=c.d div c.heads
  let n1=profileValue(pfNorm,normFw(m,s.n1,x,capture,2*blockIndex+1,operatorTrace))
  let q=profileValue(pfQkv,affine(m,r,s.q,n1.output,operatorTrace))
  let k=profileValue(pfQkv,affine(m,r,s.k,n1.output,operatorTrace))
  let v=profileValue(pfQkv,affine(m,r,s.v,n1.output,operatorTrace))
  profileVoid(pfRope):
    rotateObserved(q,b,t,c.heads,dh,start,F(c.ropeBase),false,ropeTraceKey(m,s.q),operatorTrace)
    rotateObserved(k,b,t,c.kvHeads,dh,start,F(c.ropeBase),false,ropeTraceKey(m,s.k),operatorTrace)
  let qh=headView(q,b,t,c.heads,dh)
  let kh=headView(k,b,t,c.kvHeads,dh)
  let vh=headView(v,b,t,c.kvHeads,dh)
  let attCfg=typedAttentionConfig(causal=c.causal,window=c.window,gradientAccumulation=c.gradientAccumulation,backwardTuning=c.attentionBackwardTuning)
  var a:TensorOf[F]
  var att:TypedAttentionCache[F]
  if cache!=nil:
    if capture or not c.causal: invalid("cached typed Transformer is inference-only and causal")
    profileVoid(pfCacheAppend):
      cache.appendKv(kh,vh)
    a=profileValue(pfAttention,typedAttentionCached(qh,cache,attCfg))
  else:
    let fw=profileValue(pfAttention,typedAttentionForward(qh,kh,vh,attCfg,capture))
    a=fw.output;att=fw.cache
  let merged=profileValue(pfMerge,mergeHeads(a))
  let projected=profileValue(pfOut,affine(m,r,s.o,merged,operatorTrace))
  let z=profileValue(pfResidual,residual(x,projected))
  let n2=profileValue(pfNorm,normFw(m,s.n2,z,capture,2*blockIndex+2,operatorTrace))
  let pre=profileValue(pfFfIn,affine(m,r,s.up,n2.output,operatorTrace))
  let act=profileValue(pfActivation,activate(pre,c.activation))
  let down=profileValue(pfFfOut,affine(m,r,s.down,act,operatorTrace))
  result.y=profileValue(pfResidual,residual(z,down))
  when defined(nimmlOperatorTrace63):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.o.w].stableKey,kind:"residualForward",
        inputs: @[x.to(F),projected.to(F)],outputs: @[z.to(F)]))
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.up.w].stableKey,kind:"activationForward",
        inputs: @[pre.to(F)],outputs: @[act.to(F)]))
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.down.w].stableKey,kind:"residualForward",
        inputs: @[z.to(F),down.to(F)],outputs: @[result.y.to(F)]))
  if capture:
    result.tape=BlockTape[F](n1:n1.cache,n2:n2.cache,attention:att,
      a:n1.output,merged:merged,h:n2.output,pre:pre,act:act)

proc stage[F:SomeFloat](grads:var seq[TensorOf[F]]; idx:int; g:TensorOf[F]) =
  if grads[idx]==nil: grads[idx]=g
  else:
    if grads[idx].shape!=g.shape: invalid("tied gradient geometry")
    for i in 0..<g.numel: grads[idx].basePtr[i]+=g.basePtr[i]

proc gradientRowSum*[F:SomeFloat](g:TensorOf[F]):TensorOf[F] =
  ## Ordered same-dtype bias reduction. SIMD across columns, not across
  ## reduction terms. Nonfinite SIMD lanes replay sumAs (including its
  ## scaled overflow recovery); unsupported features use sumAs directly.
  checkTensor(g)
  if g.requiresGrad or g.shape.len!=2:invalid("raw gradient row reduction requires rank 2")
  result=emptyOf[F]([g.shape[1]])
  let kernel=orderedAttentionDispatch(F is float64)
  let width=g.shape[1]
  var vectorWidth=0
  if kernel.rows!=nil and g.shape[0]>0 and g.strides[1]==1 and g.strides[0]>=width:
    vectorWidth=(width div kernel.lanes)*kernel.lanes
    if vectorWidth>0:
      kernel.rows(result.basePtr,g.basePtr,nil,int64(g.shape[0]),int64(vectorWidth),
        int64(g.strides[0]),0)
  let gt=unsafeTranspose(g)
  for i in 0..<width:
    if i>=vectorWidth or not finite(result.basePtr[i]):
      result.basePtr[i]=sumAs(unsafeSlice(gt,0,i,i+1),F)

proc accumulateEmbeddingRows*[F:SomeFloat](staged,g:TensorOf[F];ids:openArray[TokenId];
    accumulation=tgaCompensated) =
  ## Accumulate into a private, detached staged gradient. The caller must
  ## discard it on numerical rejection; never pass a published owner.
  ## Metadata is O(tokens), not O(vocab*width). All IDs validated first.
  checkTensor(staged);checkTensor(g)
  if staged.requiresGrad or g.requiresGrad or staged.shape.len!=2 or g.shape.len!=2 or
      not staged.isContiguous or staged.shape[1]!=g.shape[1] or ids.len!=g.shape[0] or
      staged.unsafeStorage==g.unsafeStorage:
    invalid("embedding gradient geometry/alias")
  let width=g.shape[1];let dst=staged.basePtr;let src=g.basePtr
  for id in ids:discard checkedTokenId(id,staged.shape[0])
  if accumulation==tgaNative:
    for i,id in ids:
      for z in 0..<width:dst[int(id)*width+z]+=src[i*g.strides[0]+z*g.strides[1]]
  else:
    # Preserve the input order for each repeated token; other rows are
    # independent. A tied LM head's prior gradient is the first term.
    var byId=initTable[TokenId,seq[int64]]()
    for i,id in ids:byId.mgetOrPut(id,@[]).add(int64(i))
    let kernel=orderedAttentionDispatch(F is float64)
    for id,indices in byId.pairs:
      let base=int(id)*width
      var vectorWidth=0
      if kernel.rows!=nil and g.strides[1]==1 and g.strides[0]>=width:
        vectorWidth=(width div kernel.lanes)*kernel.lanes
        if vectorWidth>0:
          kernel.rows(addr dst[base],src,unsafeAddr indices[0],int64(indices.len),
            int64(vectorWidth),int64(g.strides[0]),1)
      for z in vectorWidth..<width:
        var sum=dst[base+z];var corr=F(0)
        for i in indices:
          let x=src[int(i)*g.strides[0]+z*g.strides[1]]
          let t=sum+x
          if abs(sum)>=abs(x):corr+=(sum-t)+x
          else:corr+=(x-t)+sum
          sum=t
        dst[base+z]=sum+corr
      for z in 0..<width:
        if not finite(dst[base+z]):numeric("nonfinite embedding gradient")
  # The eventual owner transaction validates all staged gradients, including
  # untouched rows. The native reference also rejects touched nonfinite rows.
  if accumulation==tgaNative:
    for id in ids:
      for z in 0..<width:
        if not finite(dst[int(id)*width+z]):numeric("nonfinite embedding gradient")

proc residualGradient3[F:SomeFloat](a,b,c:TensorOf[F];accumulation:TypedGradientAccumulation):TensorOf[F] =
  if accumulation==tgaNative:return residual(residual(a,b),c)
  if a.shape!=b.shape or a.shape!=c.shape:invalid("typed residual gradient geometry")
  result=emptyOf[F](a.shape)
  let ap=a.basePtr;let bp=b.basePtr;let cp=c.basePtr;let outp=result.basePtr
  for i in 0..<a.numel:
    let x=ap[i];let y=bp[i];let z=cp[i]
    let t=x+y
    let corr=if abs(x)>=abs(y):(x-t)+y else:(y-t)+x
    let u=t+z
    let err=if abs(t)>=abs(z):(t-u)+z else:(z-u)+t
    outp[i]=u+(corr+err)
  ensureFinite(result)

proc affineVjp[F:SomeFloat](m:TypedTransformer[F];r:seq[TypedRead[F]];s:Affine;
    x,g:TensorOf[F];grads:var seq[TensorOf[F]];
    biasTrace:ptr seq[TypedBiasAdjoint[F]]=nil;
    operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):TensorOf[F] =
  let accurate=m.cfg.gradientProducts in {tgpAccurate,tgpAffineOnly,tgpAccurateResidual}
  if m.owners[s.w].isTrainable:
    let a=if s.transpose:unsafeTranspose(g) else:unsafeTranspose(x)
    let b=if s.transpose:x else:g
    let dw=if accurate:matmulProductAccurate(a,b) else:matmulAs(a,b,F,F,F)
    stage(grads,s.w,dw)
  if s.b>=0 and m.owners[s.b].isTrainable:
    let db=gradientRowSum(g)
    if biasTrace!=nil:
      biasTrace[].add(TypedBiasAdjoint[F](key:m.owners[s.b].stableKey,upstream:g.to(F)))
    stage(grads,s.b,db)
  result=readParameterMatmul(r[s.w],g,not s.transpose,accurateProducts=accurate)
  ensureFinite(result)
  when defined(nimmlOperatorTrace63):
    if operatorTrace!=nil:
      let weight=m.owners[s.w].valueAs(F)
      let w=if s.transpose:weight else:unsafeTranspose(weight).to(F)
      let other=readParameterMatmul(r[s.w],g,not s.transpose,accurateProducts=not accurate)
      ensureFinite(other)
      # Same actual frozen input, alternate native product kernel; order
      # of outputs is always actual, rounded, accurate.
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.w].stableKey,kind:"affineDx",
        inputs: @[g.to(F),w],outputs: @[result.to(F),
          (if accurate:other else:result.to(F)),(if accurate:result.to(F) else:other)]))

proc normVjp[F:SomeFloat](m:TypedTransformer[F];s:Norm;cache:TypedNormCache[F];
    g:TensorOf[F];grads:var seq[TensorOf[F]];
    operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):TensorOf[F] =
  let back=case m.cfg.gradientProducts
    of tgpNormResidual,tgpAccurateResidual:typedNormBackwardAccurate(cache,g,residualProjection=true)
    of tgpAccurate,tgpNormOnly:typedNormBackwardAccurate(cache,g)
    else:typedNormBackward(cache,g)
  if m.owners[s.gamma].isTrainable: stage(grads,s.gamma,back.dGamma)
  if m.owners[s.beta].isTrainable: stage(grads,s.beta,back.dBeta)
  when defined(nimmlOperatorTrace):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.gamma].stableKey,kind:"norm",
        inputs:normTraceInputs(cache) & @[g.to(F)],outputs: @[back.dx.to(F),back.dGamma.to(F),back.dBeta.to(F)]))
  back.dx

proc blockVjp[F:SomeFloat](m:TypedTransformer[F];s:BlockSpec;r:seq[TypedRead[F]];
    tape:BlockTape[F];g:TensorOf[F];b,t:int;grads:var seq[TensorOf[F]];
    biasTrace:ptr seq[TypedBiasAdjoint[F]]=nil;
    operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):TensorOf[F] =
  let c=m.cfg;let dh=c.d div c.heads
  let ga=affineVjp(m,r,s.down,tape.act,g,grads,biasTrace,operatorTrace)
  let gp=activationVjp(ga,tape.pre,c.activation)
  let gn2=affineVjp(m,r,s.up,tape.h,gp,grads,biasTrace,operatorTrace)
  let n2=normVjp(m,s.n2,tape.n2,gn2,grads,operatorTrace)
  let gz=residual(g,n2)
  when defined(nimmlOperatorTrace):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.up.w].stableKey,kind: $c.activation,
        inputs: @[tape.pre.to(F),ga.to(F)],outputs: @[gp.to(F)]))
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.n2.gamma].stableKey,kind:"residual2",
        inputs: @[g.to(F),n2.to(F)],outputs: @[gz.to(F)]))
  let gm=affineVjp(m,r,s.o,tape.merged,gz,grads,biasTrace,operatorTrace)
  let attentionUpstream=headView(gm,b,t,c.heads,dh)
  let da=typedAttentionBackward(tape.attention,attentionUpstream)
  when defined(nimmlOperatorTrace):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.o.w].stableKey,kind:"attention",
        inputs:attentionTraceInputs(tape.attention) & @[attentionUpstream.to(F)],
        outputs: @[da.dq.to(F),da.dk.to(F),da.dv.to(F)]))
      when defined(nimmlOperatorTrace64):
        operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.o.w].stableKey,kind:"attentionStages64",
          inputs:attentionTraceInputs(tape.attention) & @[attentionUpstream.to(F)],
          outputs: @[attentionBackwardStageReplay(tape.attention,attentionUpstream)]))
  let dq=mergeHeads(da.dq);let dk=mergeHeads(da.dk);let dv=mergeHeads(da.dv)
  rotateObserved(dq,b,t,c.heads,dh,0,F(c.ropeBase),true,ropeTraceKey(m,s.q),operatorTrace)
  rotateObserved(dk,b,t,c.kvHeads,dh,0,F(c.ropeBase),true,ropeTraceKey(m,s.k),operatorTrace)
  let aq=affineVjp(m,r,s.q,tape.a,dq,grads,biasTrace,operatorTrace)
  let ak=affineVjp(m,r,s.k,tape.a,dk,grads,biasTrace,operatorTrace)
  let av=affineVjp(m,r,s.v,tape.a,dv,grads,biasTrace,operatorTrace)
  let joined=residualGradient3(aq,ak,av,c.gradientAccumulation)
  let n1=normVjp(m,s.n1,tape.n1,joined,grads,operatorTrace)
  result=residual(gz,n1)
  when defined(nimmlOperatorTrace):
    if operatorTrace!=nil:
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.n1.gamma].stableKey,kind:"residual3",
        inputs: @[aq.to(F),ak.to(F),av.to(F)],outputs: @[joined.to(F)]))
      operatorTrace[].add(TypedOperatorAdjoint[F](key:m.owners[s.n1.gamma].stableKey,kind:"residual2",
        inputs: @[gz.to(F),n1.to(F)],outputs: @[result.to(F)]))

proc predict*[F:SomeFloat](m:TypedTransformer[F]; x:TensorOf[F]):TensorOf[F] =
  if m==nil: invalid("nil typed Transformer")
  let input=flatten(x,m.cfg.d);ensureFinite(input)
  let b=x.shape[0];let t=x.shape[1]
  var y:TensorOf[F]
  withTypedReads(m.owners,F,proc(r:seq[TypedRead[F]]) =
    var h=input
    for i,s in m.blocks: h=blockFw(m,s,r,h,b,t,0,false,i).y
    y=h.reshape([b,t,m.cfg.d]))
  y

proc accumulateTransformerGradient*[F:SomeFloat](m:TypedTransformer[F];x,upstream:TensorOf[F]):
    TypedTransformerGradResult[F] =
  ## Raw VJP; transactionally add to pending gradients, including tied owners.
  if m==nil: invalid("nil typed Transformer")
  let input=flatten(x,m.cfg.d);let g=flatten(upstream,m.cfg.d)
  if x.shape!=upstream.shape: invalid("typed Transformer adjoint shape")
  let b=x.shape[0];let t=x.shape[1]
  var batch:TypedTransformerGradResult[F]
  try:
    ensureFinite(input);ensureFinite(g)
    withTypedReads(m.owners,F,proc(r:seq[TypedRead[F]]) =
      var h=input
      var tapes:seq[BlockTape[F]]
      var grads=newSeq[TensorOf[F]](m.owners.len)
      for i,s in m.blocks:
        let fw=blockFw(m,s,r,h,b,t,0,true,i)
        h=fw.y;tapes.add(fw.tape)
      var dx=g
      for i in countdown(m.blocks.high,0):
        dx=blockVjp(m,m.blocks[i],r,tapes[i],dx,b,t,grads)
        tapes[i]=BlockTape[F]()
      batch=TypedTransformerGradResult[F](output:h.reshape(x.shape),
        inputGradient:dx.reshape(x.shape),accepted:commitReadGradients(r,grads)))
  except TypedNumericalError: discard
  batch

proc checkIds[F](m:TypedLanguageModel[F];ids:TokenIds) =
  if m==nil or ids.shape.len!=2 or ids.shape[0]<=0 or ids.shape[1]<=0 or
      ids.shape[1]>m.maxTokens or tokenNumel(ids.shape)!=ids.data.len:
    invalid("typed LM token geometry")
  for id in ids.data: discard checkedTokenId(id,m.vocab)

proc lmFw[F:SomeFloat](m:TypedLanguageModel[F];r:seq[TypedRead[F]];
    ids:TokenIds;start:int;capture:bool; caches:seq[TypedKvCache[F]];lastOnly:bool;
    operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil):
    tuple[logits,finalX:TensorOf[F],norm:TypedNormCache[F],tapes:seq[BlockTape[F]]] =
  let b=ids.shape[0];let t=ids.shape[1]
  var h=profileValue(pfEmbedding,readParameterRows(r[m.embedding],ids.data))
  for i,s in m.body.blocks:
    let fw=blockFw(m.body,s,r,h,b,t,start,capture,i,(if caches.len==0:nil else:caches[i]),operatorTrace)
    h=fw.y
    if capture: result.tapes.add(fw.tape)
  if lastOnly:
    if b!=1 or capture: invalid("last-only typed LM path requires one inference sequence")
    h=unsafeSlice(h,0,t-1,t)
  let n=profileValue(pfNorm,normFw(m.body,m.finalNorm,h,capture,2*m.body.blocks.len+1,operatorTrace))
  result.finalX=n.output;result.norm=n.cache
  result.logits=profileValue(pfHead,affine(m.body,r,m.head,n.output,operatorTrace))

proc predict*[F:SomeFloat](m:TypedLanguageModel[F];ids:TokenIds):TensorOf[F] =
  checkIds(m,ids)
  var y:TensorOf[F]
  withTypedReads(m.body.owners,F,proc(r:seq[TypedRead[F]]) =
    let fw=lmFw(m,r,ids,0,false,@[],false)
    y=fw.logits.reshape([ids.shape[0],ids.shape[1],m.vocab]))
  y

proc accumulateLanguageLoss*[F:SomeFloat](m:TypedLanguageModel[F];ids,labels:TokenIds;
    lossScale=1.0;captureBiasAdjoints=false;captureOperatorAdjoints:static bool=false):TypedLanguageBatch[F] =
  ## SUM token CE, no implicit shifting, padding or division. Stage every
  ## gradient incl. tied embedding/head before committing any owner.
  ## Optional diagnostics snapshot each affine bias upstream before its
  ## reduction; normal execution holds no extra activation tensors.
  when captureOperatorAdjoints:
    static:doAssert defined(nimmlOperatorTrace),"requires -d:nimmlOperatorTrace"
  checkIds(m,ids);checkIds(m,labels)
  if ids.shape!=labels.shape or not finite(F(lossScale)) or F(lossScale)<=F(0):
    invalid("typed LM labels/loss scale")
  let b=ids.shape[0];let t=ids.shape[1]
  var labs=newSeq[int](labels.data.len)
  for i,id in labels.data: labs[i]=int(id)
  var batch=TypedLanguageBatch[F](tokens:labs.len)
  try:
    withTypedReads(m.body.owners,F,proc(r:seq[TypedRead[F]]) =
      when captureOperatorAdjoints:
        let operatorTrace=addr batch.operatorAdjoints
      else:
        let operatorTrace:ptr seq[TypedOperatorAdjoint[F]]=nil
      var fw=lmFw(m,r,ids,0,true,@[],false,operatorTrace)
      batch.logits=fw.logits.reshape([b,t,m.vocab])
      let loss=crossEntropyLogitsRaw(fw.logits,labs,m.body.cfg.accurateLoss)
      batch.sumLoss=loss.sumLoss
      let g=loss.gradient
      for i in 0..<g.numel: g.basePtr[i]*=F(lossScale)
      ensureFinite(g)
      var grads=newSeq[TensorOf[F]](m.body.owners.len)
      let trace=if captureBiasAdjoints:addr batch.biasAdjoints else:nil
      let gn=affineVjp(m.body,r,m.head,fw.finalX,g,grads,trace,operatorTrace)
      var dx=normVjp(m.body,m.finalNorm,fw.norm,gn,grads,operatorTrace)
      for i in countdown(m.body.blocks.high,0):
        dx=blockVjp(m.body,m.body.blocks[i],r,fw.tapes[i],dx,b,t,grads,trace,operatorTrace)
        fw.tapes[i]=BlockTape[F]()
      if m.body.owners[m.embedding].isTrainable:
        # Adopt the head-owned gradient if tied, otherwise allocate once.
        if grads[m.embedding]==nil: grads[m.embedding]=zerosOf[F]([m.vocab,m.body.cfg.d])
        accumulateEmbeddingRows(grads[m.embedding],dx,ids.data,m.body.cfg.gradientAccumulation)
      batch.accepted=finite(batch.sumLoss) and commitReadGradients(r,grads))
  except TypedNumericalError: batch.accepted=false
  if not batch.accepted:
    batch.biasAdjoints.setLen(0)
    when defined(nimmlOperatorTrace):batch.operatorAdjoints.setLen(0)
  batch

proc checkBinding[F](m:TypedLanguageModel[F]; o:TypedOptimizer; clean:bool) =
  if m==nil or o==nil: invalid("nil typed LM/optimizer")
  let owners=o.parameters
  if owners.len!=m.body.owners.len: invalid("typed LM optimizer owner set mismatch")
  var mapped=initTable[string,TypedParameter]()
  for p in owners: mapped[p.stableKey]=p
  for p in m.body.owners:
    if not mapped.hasKey(p.stableKey) or mapped[p.stableKey]!=p:
      invalid("typed LM optimizer owner identity mismatch")
    if clean and p.hasGradient: invalid("typed LM step requires no pending gradients")

proc trainTypedLanguageStep*[F:SomeFloat](m:TypedLanguageModel[F];o:TypedOptimizer;
    ids,labels:TokenIds;lossScale=1.0):TypedLanguageTrainResult[F] =
  checkBinding(m,o,true)
  result.batch=accumulateLanguageLoss(m,ids,labels,lossScale)
  if result.batch.accepted:
    result.update=o.step(lossScale=lossScale,divisor=float64(result.batch.tokens))
  else: result.update=TypedStepResult(status:typedSkippedNonFinite)

proc typedLanguageSampling*(temperature=0.0;topK=0;topP=1.0):TypedLanguageSampling =
  if not finite(temperature) or temperature<0 or topK<0 or not finite(topP) or topP<=0 or topP>1:
    invalid("invalid typed sampling")
  TypedLanguageSampling(temperature:temperature,topK:topK,topP:topP)

proc revisionSnapshot[F](m:TypedLanguageModel[F]):seq[uint64] =
  for p in m.body.owners: result.add(p.parameterGeneration)

proc newTypedGenerationSession*[F:SomeFloat](m:TypedLanguageModel[F]; capacity:int;
    pageSize=16;maxPayloadBytes=0;sampling=typedLanguageSampling();eos= -1;
    seed=0'u64;prefillThreads=0;decodeThreads=0):TypedGenerationSession[F] =
  ## Zero inherits the enclosing ceiling. A one-token append uses the
  ## decode budget, including the first token of an empty session.
  if prefillThreads<0 or decodeThreads<0:invalid("negative typed generation thread budget")
  if m==nil or capacity<=0 or capacity>m.maxTokens or pageSize<=0 or maxPayloadBytes<0 or
      eos < -1 or eos>=m.vocab: invalid("invalid typed generation capacity/config")
  discard typedLanguageSampling(sampling.temperature,sampling.topK,sampling.topP)
  if not finite(F(sampling.temperature)) or (sampling.temperature>0 and F(sampling.temperature)==F(0)) or
      F(sampling.topP)<=F(0): invalid("sampling config not representable in compute dtype")
  result=TypedGenerationSession[F](model:m,revisions:revisionSnapshot(m),capacity:capacity,
    prefillThreads:prefillThreads,decodeThreads:decodeThreads,
    pageSize:min(pageSize,capacity),budget:maxPayloadBytes,sampling:sampling,eos:eos,random:newRng(seed))
  let c=m.body.cfg;let dh=c.d div c.heads
  var reserved=0
  for s in m.body.blocks:
    let cache=newTypedKvCache(1,c.kvHeads,dh,dh,capacity,F,pageSize=result.pageSize)
    if cache.kvStats.reservedBytes>high(int)-reserved: invalid("typed LM KV reservation overflow")
    reserved+=cache.kvStats.reservedBytes
    if maxPayloadBytes>0 and reserved>maxPayloadBytes: invalid("typed LM aggregate KV budget exceeded")
    result.caches.add(cache)

proc sessionStats*[F](s:TypedGenerationSession[F]):TypedGenerationStats =
  if s==nil: invalid("nil typed session")
  result.tokens=s.history.len;result.capacity=s.capacity;result.finished=s.finished
  for cache in s.caches:
    let v=cache.kvStats
    inc result.pages,v.pages
    inc result.allocatedBytes,v.allocatedBytes
    inc result.reservedBytes,v.reservedBytes

proc sessionTokens*[F](s:TypedGenerationSession[F]):seq[TokenId] =
  if s==nil: invalid("nil typed session")
  @(s.history)

proc sessionLogits*[F:SomeFloat](s:TypedGenerationSession[F]):TensorOf[F] =
  if s==nil or s.last==nil: invalid("typed session has no logits")
  if s.revisions!=revisionSnapshot(s.model): invalid("stale typed generation session")
  s.last.to(F)

proc appendPhase[F:SomeFloat](s:TypedGenerationSession[F];ids:openArray[int];
    allLogits:bool):TensorOf[F] =
  ## Chunk prefill/decode, one sequence. Commit tokens, last logits and all KV
  ## lengths together. Any recoverable error rolls back all previously appended
  ## layer pages, including when a later layer or logits allocation fails.
  if s==nil or s.finished or ids.len==0 or ids.len>s.capacity-s.history.len:
    invalid("typed generation append out of range or finished")
  let input=tokenIds(ids)
  checkIds(s.model,input)
  let old=s.history.len
  var y,last:TensorOf[F]
  var committed=false
  try:
    profileVoid(pfReadScope):
      withTypedReads(s.model.body.owners,F,proc(r:seq[TypedRead[F]]) =
        if revisionSnapshot(s.model)!=s.revisions: invalid("stale typed generation session")
        let fw=profileValue(pfModel,lmFw(s.model,r,input,old,false,s.caches,not allLogits))
        let n=fw.logits.shape[0]
        y=fw.logits.reshape([1,n,s.model.vocab])
        last=unsafeSlice(y,1,n-1,n).to(F))
    s.history.add(input.data)
    s.last=last
    committed=true
  finally:
    if not committed:
      for cache in s.caches:
        if cache.kvStats.tokens>old:cache.truncateKv(old)
  y

proc appendTypedTokens*[F:SomeFloat](s:TypedGenerationSession[F];ids:openArray[int];
    allLogits=false):TensorOf[F] =
  ## Synchronous scope, including rollback. Never resize or replace the pool.
  if s==nil:invalid("nil typed session")
  let decode=ids.len==1
  let limit=if decode:s.decodeThreads else:s.prefillThreads
  withGemvDecode(decode):
    if limit>0:
      withThreadBudget(limit):
        result=appendPhase(s,ids,allLogits)
    else:
      result=appendPhase(s,ids,allLogits)

proc sample[F:SomeFloat](logits:TensorOf[F];cfg:TypedLanguageSampling;r:Rng):int =
  ensureFinite(logits)
  let p=logits.basePtr;let n=logits.numel
  if cfg.temperature==0:
    for i in 1..<n:
      if p[i]>p[result]: result=i
    return
  var ids=newSeq[int](n)
  for i in 0..<n:ids[i]=i
  ids.sort(proc(a,b:int):int =
    let c=cmp(p[b],p[a])
    if c==0:cmp(a,b) else:c)
  if cfg.topK>0:ids.setLen(min(n,cfg.topK))
  var weights=newSeq[F](ids.len)
  var mass=F(0)
  for j,id in ids:
    weights[j]=exp((p[id]-p[ids[0]])/F(cfg.temperature))
    mass+=weights[j]
  if not finite(mass) or mass<=F(0):numeric("invalid typed sampling mass")
  var keep=0;var subtotal=F(0)
  while keep<weights.len:
    subtotal+=weights[keep];inc keep
    if subtotal>=F(cfg.topP)*mass: break
  # PCG32 yields 53-bit uniform randomness, no cast-down of FP64 logits.
  let u=(uint64(r.nextU32() shr 5) shl 26) or uint64(r.nextU32() shr 6)
  let draw=float64(u)*(1.0/9007199254740992.0)*float64(subtotal)
  var cum=F(0)
  for j in 0..<keep:
    cum+=weights[j]
    if draw<float64(cum):return ids[j]
  ids[keep-1]

proc generateTypedNext*[F:SomeFloat](s:TypedGenerationSession[F]):TokenId =
  if s==nil or s.last==nil or s.finished or s.history.len>=s.capacity:
    invalid("typed session cannot generate")
  if revisionSnapshot(s.model)!=s.revisions: invalid("stale typed generation session")
  # Commit RNG only if every cache and output has committed.
  let random=Rng(st:s.random.st,spareGauss:s.random.spareGauss,hasSpareGauss:s.random.hasSpareGauss)
  let id=sample(s.last,s.sampling,random)
  discard appendTypedTokens(s,[id])
  s.random=random
  s.finished=id==s.eos
  TokenId(id)

proc typedLanguageCheckpoint*[F:SomeFloat](m:TypedLanguageModel[F];o:TypedOptimizer):JsonNode =
  ## Exact owner/optimizer storage in existing typed snapshot, topology by
  ## stable keys. Does not persist private runtime caches or executable data.
  checkBinding(m,o,false)
  let c=m.body.cfg
  proc key(i:int):JsonNode =
    if i<0:newJNull() else: %m.body.owners[i].stableKey
  proc aff(a:Affine):JsonNode = %*{"weight":key(a.w),"bias":key(a.b)}
  proc nor(n:Norm):JsonNode = %*{"gamma":key(n.gamma),"beta":key(n.beta)}
  var blocks=newJArray()
  for s in m.body.blocks:
    blocks.add(%*{"norm1":nor(s.n1),"norm2":nor(s.n2),"q":aff(s.q),"k":aff(s.k),
      "v":aff(s.v),"outProj":aff(s.o),"ffIn":aff(s.up),"ffOut":aff(s.down)})
  result= %*{"schema":"nimml-typed-language/v1","dtype":ord(dtypeOf(F)),
    "config":{"d":c.d,"heads":c.heads,"kvHeads":c.kvHeads,"hidden":c.hidden,
      "causal":c.causal,"window":c.window,"epsilon":c.epsilon,"ropeBase":c.ropeBase,
      "activation":ord(c.activation),"gradientAccumulation":ord(c.gradientAccumulation),"gradientProducts":ord(c.gradientProducts),"forwardGemv":ord(c.forwardGemv),
      "accurateLoss":c.accurateLoss,"accurateForwardAffine":c.accurateForwardAffine,"accurateForwardNorm":c.accurateForwardNorm,"accurateForwardNormSite":c.accurateForwardNormSite,"legacyPreciseNormKernel":c.legacyPreciseNormKernel,"preferAvx2Norm32":c.preferAvx2Norm32,"extendPreciseNormRows":c.extendPreciseNormRows,"attentionBackwardTuning":ord(c.attentionBackwardTuning)},"maxTokens":m.maxTokens,
    "embedding":key(m.embedding),"blocks":blocks,"finalNorm":nor(m.finalNorm),
    "head":aff(m.head),"tied":m.head.transpose,"optimizer":typedSnapshot(o)}

proc restoreTypedLanguageCheckpoint*[F:SomeFloat](j:JsonNode;_:typedesc[F]):
    tuple[model:TypedLanguageModel[F],optimizer:TypedOptimizer] =
  ## Build fresh owners; no mutation of live state on malformed snapshots.
  proc field(n:JsonNode;k:string; kinds:set[JsonNodeKind]):JsonNode =
    if n==nil or n.kind!=JObject or not n.hasKey(k) or n[k].kind notin kinds:
      invalid("invalid typed LM checkpoint field: " & k)
    n[k]
  if field(j,"schema",{JString}).getStr()!="nimml-typed-language/v1" or
      field(j,"dtype",{JInt}).getInt(-1)!=ord(dtypeOf(F)): invalid("typed LM checkpoint schema/dtype")
  let c=field(j,"config",{JObject})
  for k in ["d","heads","kvHeads","hidden","window","activation"]:
    discard field(c,k,{JInt})
  for k in ["epsilon","ropeBase"]:discard field(c,k,{JInt,JFloat})
  discard field(c,"causal",{JBool})
  discard field(j,"tied",{JBool})
  discard field(j,"maxTokens",{JInt})
  let act=c["activation"].getInt(-1)
  if act<ord(low(TypedFfnActivation)) or act>ord(high(TypedFfnActivation)):
    invalid("typed LM checkpoint activation")
  # A v1 snapshot without the new field resumes the historical native
  # gradient accumulation policy; new snapshots persist it explicitly.
  let ga=if c.hasKey("gradientAccumulation"):field(c,"gradientAccumulation",{JInt}).getInt(-1) else:ord(tgaNative)
  if ga<ord(low(TypedGradientAccumulation)) or ga>ord(high(TypedGradientAccumulation)):
    invalid("typed LM checkpoint gradient accumulation")
  let gp=if c.hasKey("gradientProducts"):field(c,"gradientProducts",{JInt}).getInt(-1) else:ord(tgpRounded)
  if gp<ord(low(TypedGradientProducts)) or gp>ord(high(TypedGradientProducts)):
    invalid("typed LM checkpoint gradient products")
  let gv=if c.hasKey("forwardGemv"):field(c,"forwardGemv",{JInt}).getBiggestInt() else:ord(tgvLegacy)
  if gv<ord(low(TypedGemvPolicy)) or gv>ord(high(TypedGemvPolicy)):
    invalid("invalid typed LM forward GEMV policy")
  let al=if c.hasKey("accurateLoss"):field(c,"accurateLoss",{JBool}).getBool() else:false
  let af=if c.hasKey("accurateForwardAffine"):field(c,"accurateForwardAffine",{JBool}).getBool() else:false
  let an=if c.hasKey("accurateForwardNorm"):field(c,"accurateForwardNorm",{JBool}).getBool() else:false
  let lk=if c.hasKey("legacyPreciseNormKernel"):field(c,"legacyPreciseNormKernel",{JBool}).getBool() else:false
  let narrow=if c.hasKey("preferAvx2Norm32"):field(c,"preferAvx2Norm32",{JBool}).getBool() else:false
  let extended=if c.hasKey("extendPreciseNormRows"):field(c,"extendPreciseNormRows",{JBool}).getBool() else:false
  let ns=if c.hasKey("accurateForwardNormSite"):field(c,"accurateForwardNormSite",{JInt}).getInt() else:0
  let at=if c.hasKey("attentionBackwardTuning"):field(c,"attentionBackwardTuning",{JInt}).getInt(-1) else:ord(tbtAdaptive)
  if at<ord(low(TypedAttentionBackwardTuning)) or at>ord(high(TypedAttentionBackwardTuning)):
    invalid("invalid typed LM backward attention tuning")
  let cfg=TypedTransformerConfig(d:c["d"].getInt(),heads:c["heads"].getInt(),
    kvHeads:c["kvHeads"].getInt(),hidden:c["hidden"].getInt(),causal:c["causal"].getBool(),
    window:c["window"].getInt(),epsilon:c["epsilon"].getFloat(),ropeBase:c["ropeBase"].getFloat(),
    activation:TypedFfnActivation(act),gradientAccumulation:TypedGradientAccumulation(ga),gradientProducts:TypedGradientProducts(gp),accurateForwardAffine:af,accurateForwardNorm:an,accurateForwardNormSite:ns,attentionBackwardTuning:TypedAttentionBackwardTuning(at),legacyPreciseNormKernel:lk,preferAvx2Norm32:narrow,extendPreciseNormRows:extended,
    forwardGemv:TypedGemvPolicy(gv),accurateLoss:al)
  checkedConfig(cfg,F)
  let o=restoreTypedOptimizer(field(j,"optimizer",{JObject}))
  var byKey=initTable[string,TypedParameter]()
  for p in o.parameters: byKey[p.stableKey]=p
  proc owner(n:JsonNode;optional=false):TypedParameter =
    if n.kind==JNull and optional:return nil
    if n.kind!=JString or not byKey.hasKey(n.getStr()):invalid("unknown checkpoint parameter key")
    byKey[n.getStr()]
  proc aff(n:JsonNode):TypedAffineSpec=typedAffine(owner(field(n,"weight",{JString})),owner(field(n,"bias",{JString,JNull}),true))
  proc nor(n:JsonNode):TypedNormSpec=typedNorm(owner(field(n,"gamma",{JString})),owner(field(n,"beta",{JString})))
  discard field(j,"blocks",{JArray})
  var blocks:seq[TypedTransformerBlockSpec]
  for s in j["blocks"]:
    blocks.add(TypedTransformerBlockSpec(norm1:nor(field(s,"norm1",{JObject})),norm2:nor(field(s,"norm2",{JObject})),
      q:aff(field(s,"q",{JObject})),k:aff(field(s,"k",{JObject})),v:aff(field(s,"v",{JObject})),outProj:aff(field(s,"outProj",{JObject})),
      ffIn:aff(field(s,"ffIn",{JObject})),ffOut:aff(field(s,"ffOut",{JObject}))))
  let m=newTypedLanguageModel(cfg,j["maxTokens"].getInt(),owner(field(j,"embedding",{JString})),blocks,
    nor(field(j,"finalNorm",{JObject})),aff(field(j,"head",{JObject})),F,tieEmbeddings=j["tied"].getBool())
  checkBinding(m,o,false)
  (m,o)
