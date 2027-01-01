## Bias-free, pre-RMSNorm causal decoder with SwiGLU and classic RoPE.
## Explicit immutable FP32 weights and independent transactional KV sessions.
const decoderHeader = currentSourcePath().parentDir / "../backend/opencl/decoder.h"
type
  OpenClDecoderConfig* = object
    modelDim*, queryHeads*, kvHeads*, hiddenDim*, vocabSize*, maxPositions*: int
    epsilon*: float32
    ropeBase*: float64
  OpenClDecoderLayerWeights* = object
    norm1*, norm2*, wq*, wk*, wv*, wo*, gate*, up*, down*: Tensor
  OpenClDecoderWeights* = object
    embedding*, finalNorm*, lmHead*: Tensor
    layers*: seq[OpenClDecoderLayerWeights]
  DecoderLayerDev = object
    norm1,norm2,wq,wk,wv,wo,gate,up,down: OpenClTensor
  OpenClDecoder* = ref object
    owner: OpenClContext
    config: OpenClDecoderConfig
    rope: OpenClRope
    embedding,finalNorm,lmHead: OpenClTensor
    layers: seq[DecoderLayerDev]
  OpenClDecoderSession* = ref object
    model: OpenClDecoder
    caches: seq[OpenClKvCache]
    batch,capacity,committed: int

const decoderKernelCacheHeader = currentSourcePath().parentDir / "../backend/opencl/decoder_kernel_cache.h"
type
  NativeDecoderKernelStats {.importc:"nml_cl_decoder_kernel_stats",bycopy,
      header:decoderKernelCacheHeader.} = object
    enabled,blocked,entries,create_calls,creates,hits: uint64
    creation_failures,release_calls,release_errors,counter_overflow: uint64
  OpenClDecoderKernelCacheStats* = object
    enabled*,blocked*,countersSaturated*: bool
    entries*,createCalls*,creates*,hits*,creationFailures*,releaseCalls*,releaseErrors*: uint64

proc nativeDecoderKernelCacheSet(ctx: ptr NativeContext; enabled: cint;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_kernel_cache_set",header:decoderKernelCacheHeader,raises:[].}
proc nativeDecoderKernelCacheGet(ctx: ptr NativeContext; output: ptr NativeDecoderKernelStats;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_kernel_cache_get",header:decoderKernelCacheHeader,raises:[].}

proc decoderKernelCacheSnapshot*(ctx: OpenClContext): OpenClDecoderKernelCacheStats =
  ## Read-only lifetime counters of the bounded CPU decoder kernel cache.
  ## Separate from bufferCacheSnapshot and resetProfile; no device commands.
  requireContext(ctx)
  var raw: NativeDecoderKernelStats
  var error: ErrorBuffer
  checked(nativeDecoderKernelCacheGet(ctx.native,addr raw,addr error[0],
    csize_t(error.len)),error)
  OpenClDecoderKernelCacheStats(enabled:raw.enabled!=0,blocked:raw.blocked!=0,
    countersSaturated:raw.counter_overflow!=0,entries:raw.entries,
    createCalls:raw.create_calls,creates:raw.creates,hits:raw.hits,
    creationFailures:raw.creation_failures,releaseCalls:raw.release_calls,
    releaseErrors:raw.release_errors)

proc nativeHeadLayout(x: ptr NativeBuffer; batch,tokens,heads,width,unpack: cint;
    y: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_head_layout",header:decoderHeader,raises:[].}
proc nativeSwiGlu(gate,up: ptr NativeBuffer; y: ptr ptr NativeBuffer;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_swiglu",header:decoderHeader,raises:[].}
proc nativeEmbedding(ids,weight: ptr NativeBuffer; vocab,width: cint;
    y: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_embedding",header:decoderHeader,raises:[].}

proc decoderRequire(ok: bool; msg: string) =
  if not ok: raise newException(OpenClError,msg)

proc decoderConfigCheck(c: OpenClDecoderConfig) =
  for d in [c.modelDim,c.queryHeads,c.kvHeads,c.hiddenDim,c.vocabSize,c.maxPositions]:
    decoderRequire(d>0 and d<=int(high(cint)),"Decoder dimensions must fit positive int32")
  decoderRequire(c.modelDim mod c.queryHeads==0 and c.queryHeads mod c.kvHeads==0,
    "Decoder head geometry mismatch")
  decoderRequire((c.modelDim div c.queryHeads) mod 2==0,"Decoder RoPE needs even head dimension")
  decoderRequire(c.vocabSize<=16777216,"Decoder vocabulary exceeds exact FP32 token IDs")
  decoderRequire(classify(c.epsilon) notin {fcNan,fcInf,fcNegInf} and c.epsilon>0,
    "Decoder epsilon must be positive finite")
  decoderRequire(classify(c.ropeBase) notin {fcNan,fcInf,fcNegInf} and c.ropeBase>1.0,
    "Decoder RoPE base must be finite and greater than one")

proc openClDecoderConfig*(modelDim,queryHeads,kvHeads,hiddenDim,vocabSize,maxPositions: int;
    epsilon=1e-6'f32; ropeBase=10000.0): OpenClDecoderConfig =
  result=OpenClDecoderConfig(modelDim:modelDim,queryHeads:queryHeads,kvHeads:kvHeads,
    hiddenDim:hiddenDim,vocabSize:vocabSize,maxPositions:maxPositions,
    epsilon:epsilon,ropeBase:ropeBase)
  decoderConfigCheck(result)

proc decoderWeight(t: Tensor; dims: openArray[int]) =
  discard checkedCount(dims)
  decoderRequire(t!=nil,"Missing decoder weight")
  checkTensor(t)
  decoderRequire(t.shape == @dims and not t.requiresGrad,"Decoder weight shape or tracked tensor")
  let host=t.contiguous
  for i in 0..<host.numel:
    if classify(host.basePtr[i]) in {fcNan,fcInf,fcNegInf}:
      raise newException(OpenClNumericalError,"Nonfinite decoder weight")

proc close(l: DecoderLayerDev) =
  for t in [l.norm1,l.norm2,l.wq,l.wk,l.wv,l.wo,l.gate,l.up,l.down]: close(t)

proc close*(m: OpenClDecoder) =
  if m==nil: return
  for l in m.layers: close(l)
  close(m.embedding); close(m.finalNorm); close(m.lmHead); close(m.rope)
  m.layers.setLen(0)
  m.embedding=nil; m.finalNorm=nil; m.lmHead=nil; m.rope=nil; m.owner=nil

proc newOpenClDecoder*(ctx: OpenClContext; config: OpenClDecoderConfig;
    weights: OpenClDecoderWeights; maxRopeTableBytes=64*1024*1024): OpenClDecoder =
  ## W matrices [in,out]; embedding [vocab,D]. No biases or implicit tying.
  ## Validate all CPU weights before allocating. Copy into private buffers.
  requireContext(ctx)
  decoderConfigCheck(config)
  decoderRequire(weights.layers.len>0,"Decoder needs at least one layer")
  let d=config.modelDim
  let k=config.kvHeads*(d div config.queryHeads)
  let f=config.hiddenDim
  let hd=d div config.queryHeads
  decoderRequire(maxRopeTableBytes>0,"Invalid RoPE table budget")
  if checkedCount([config.maxPositions,hd])>maxRopeTableBytes div sizeof(float32):
    raise newException(OpenClMemoryError,"Decoder RoPE table exceeds host budget")
  decoderWeight(weights.embedding,[config.vocabSize,d])
  decoderWeight(weights.finalNorm,[d])
  decoderWeight(weights.lmHead,[d,config.vocabSize])
  for l in weights.layers:
    decoderWeight(l.norm1,[d]); decoderWeight(l.norm2,[d])
    decoderWeight(l.wq,[d,d]); decoderWeight(l.wk,[d,k]); decoderWeight(l.wv,[d,k])
    decoderWeight(l.wo,[d,d]); decoderWeight(l.gate,[d,f])
    decoderWeight(l.up,[d,f]); decoderWeight(l.down,[f,d])
  result=OpenClDecoder(owner:ctx,config:config,layers:newSeq[DecoderLayerDev](weights.layers.len))
  try:
    result.rope=newOpenClRope(ctx,hd,config.maxPositions,base=config.ropeBase,
                             layout=oclRopeRotateHalf,maxTableBytes=maxRopeTableBytes)
    result.embedding=toDevice(ctx,weights.embedding)
    result.finalNorm=toDevice(ctx,weights.finalNorm)
    result.lmHead=toDevice(ctx,weights.lmHead)
    for i,l in weights.layers:
      result.layers[i].norm1=toDevice(ctx,l.norm1)
      result.layers[i].norm2=toDevice(ctx,l.norm2)
      result.layers[i].wq=toDevice(ctx,l.wq)
      result.layers[i].wk=toDevice(ctx,l.wk)
      result.layers[i].wv=toDevice(ctx,l.wv)
      result.layers[i].wo=toDevice(ctx,l.wo)
      result.layers[i].gate=toDevice(ctx,l.gate)
      result.layers[i].up=toDevice(ctx,l.up)
      result.layers[i].down=toDevice(ctx,l.down)
    # Activate lazily only after the immutable model was fully constructed.
    # No kernel is created here. GPU contexts leave the cache disabled.
    if not ctx.info.isGpu:
      var error: ErrorBuffer
      checked(nativeDecoderKernelCacheSet(ctx.native,1,addr error[0],
        csize_t(error.len)),error)
  except:
    close(result)
    raise

proc requireDecoder(m: OpenClDecoder) =
  decoderRequire(m!=nil and m.owner!=nil,"Decoder is nil or closed")
  requireContext(m.owner)

proc decoderConfig*(m: OpenClDecoder): OpenClDecoderConfig =
  requireDecoder(m)
  m.config

proc decoderLayerCount*(m: OpenClDecoder): int =
  requireDecoder(m)
  m.layers.len

proc headLayout(x: OpenClTensor; batch,tokens,heads,width: int;
                unpack: bool): OpenClTensor =
  requireTensor(x)
  let flat=[batch*tokens,heads*width]
  let packed=[batch,heads,tokens,width]
  decoderRequire(x.dims == (if unpack: @packed else: @flat),"Decoder head layout shape")
  var error: ErrorBuffer
  try:
    result=outputTensor(x.owner,if unpack: @flat else: @packed)
    checked(nativeHeadLayout(x.native,cint(batch),cint(tokens),cint(heads),cint(width),
      cint(ord(unpack)),addr result.native,addr error[0],csize_t(error.len)),error)
  except:
    close(result)
    raise

proc takeOwnedShape(x: var OpenClTensor; dims: openArray[int]): OpenClTensor =
  ## PRIVATE ownership transfer only: x is a fresh, unpublished intermediate.
  ## No aliases escape the decoder. Never retag a caller-supplied tensor.
  requireTensor(x)
  decoderRequire(checkedCount(dims)==x.count,"Decoder owned reshape count")
  x.dims= @dims
  result=x
  x=nil

proc takeHeadLayout(x: var OpenClTensor; batch,tokens,heads,width: int;
                    unpack: bool): OpenClTensor =
  # Swapping T and H does not change flat order if either is 1. Consume the
  # private projection/attention result rather than copy it on that path.
  if tokens==1 or heads==1:
    let flat=[batch*tokens,heads*width]
    let packed=[batch,heads,tokens,width]
    requireTensor(x)
    decoderRequire(x.dims == (if unpack: @packed else: @flat),"Decoder head layout shape")
    result=takeOwnedShape(x,if unpack: @flat else: @packed)
  else:
    result=headLayout(x,batch,tokens,heads,width,unpack)
    close(x)
    x=nil

proc decoderGate(gate,up: OpenClTensor): OpenClTensor =
  sameShape(gate,up)
  var error: ErrorBuffer
  try:
    result=outputTensor(gate.owner,gate.dims)
    checked(nativeSwiGlu(gate.native,up.native,addr result.native,
      addr error[0],csize_t(error.len)),error)
    decoderFinite(result)
  except:
    close(result)
    raise

proc nativeDecoderQkv(x,wq,wk,wv,rope: ptr NativeBuffer;
    batch,tokens,hq,hkv,width,positions,offset: cint;
    q,k,v: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_qkv",header:decoderHeader,raises:[].}

proc nativeDecoderQkv4(x,wq,wk,wv,rope: ptr NativeBuffer;
    batch,tokens,hq,hkv,width,positions,offset: cint;
    q,k,v: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_qkv4",header:decoderHeader,raises:[].}

proc nativeDecoderGateUp(x,gate,up: ptr NativeBuffer; rows,inner,hidden: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_gate_up",header:decoderHeader,raises:[].}

proc nativeDecoderGateUp4(x,gate,up: ptr NativeBuffer; rows,inner,hidden: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_gate_up4",header:decoderHeader,raises:[].}

proc fusedDecoderQkv(m: OpenClDecoder; l: DecoderLayerDev; x: OpenClTensor;
                     batch,tokens,offset: int): tuple[q,k,v:OpenClTensor] =
  ## Only the private decoder uses this path: norm is already checked and
  ## weights/table are immutable. Invalid raw projected pairs become NaN;
  ## all rotated Q/K/V must be finite-checked by attention before KV staging.
  let c=m.config
  let hd=c.modelDim div c.queryHeads
  var error: ErrorBuffer
  try:
    result.q=outputTensor(m.owner,[batch,c.queryHeads,tokens,hd])
    result.k=outputTensor(m.owner,[batch,c.kvHeads,tokens,hd])
    result.v=outputTensor(m.owner,[batch,c.kvHeads,tokens,hd])
    let project=if m.owner.info.isGpu: nativeDecoderQkv else: nativeDecoderQkv4
    checked(project(x.native,l.wq.native,l.wk.native,l.wv.native,
      m.rope.table.native,cint(batch),cint(tokens),cint(c.queryHeads),cint(c.kvHeads),
      cint(hd),cint(m.rope.positions),cint(offset),addr result.q.native,
      addr result.k.native,addr result.v.native,addr error[0],csize_t(error.len)),error)
  except:
    close(result.q); close(result.k); close(result.v)
    raise

proc fusedDecoderGateUp(m: OpenClDecoder; l: DecoderLayerDev;
                        x: OpenClTensor; rows: int): OpenClTensor =
  let c=m.config
  var error: ErrorBuffer
  try:
    result=outputTensor(m.owner,[rows,c.hiddenDim])
    let project=if m.owner.info.isGpu: nativeDecoderGateUp else: nativeDecoderGateUp4
    checked(project(x.native,l.gate.native,l.up.native,cint(rows),
      cint(c.modelDim),cint(c.hiddenDim),addr result.native,
      addr error[0],csize_t(error.len)),error)
    decoderFinite(result)
  except:
    close(result)
    raise

proc nativeDecoderPrefillMatmul(a,b: ptr NativeBuffer; rows,inner,cols: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_prefill_matmul8",header:decoderHeader,raises:[].}

proc nativeDecoderSmallMatmul4(a,b: ptr NativeBuffer; rows,inner,cols: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_small_matmul4",header:decoderHeader,raises:[].}

proc decoderMatmul(a,b: OpenClTensor): OpenClTensor =
  ## CPU-test aligned 8x8 or fallback 4x4 prefill register blocks,
  ## contiguous four-column vectors
  ## for eligible small projections. Public matmul and GPU paths unchanged.
  requirePair(a,b)
  decoderRequire(a.dims.len==2 and b.dims.len==2 and a.dims[1]==b.dims[0],
                 "Decoder matrix geometry")
  let (rows,inner,cols)=(a.dims[0],a.dims[1],b.dims[1])
  if a.owner.info.isGpu or rows==0 or inner<1 or
      (if rows<8: cols<4 or cols mod 4!=0 else: cols<8):
    return matmul(a,b)
  var error: ErrorBuffer
  try:
    result=outputTensor(a.owner,[rows,cols])
    let project=if rows<8: nativeDecoderSmallMatmul4 else: nativeDecoderPrefillMatmul
    checked(project(a.native,b.native,cint(rows),cint(inner),
      cint(cols),addr result.native,addr error[0],csize_t(error.len)),error)
  except:
    close(result)
    raise

proc nativeDecoderResidual(a,b,skip: ptr NativeBuffer; rows,inner,cols: cint;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_residual",header:decoderHeader,raises:[].}

proc decoderResidualProjection(a: OpenClTensor; w,skip: OpenClTensor): OpenClTensor =
  ## Consumes only a fresh private intermediate. skip remains unchanged.
  ## The CPU small-row kernel preserves ordered dot FMA then FP32 add.
  ## A finite residual cannot hide a nonfinite projection, and a nonfinite
  ## sum is rejected at exactly the existing validation boundary.
  requirePair(a,w)
  requirePair(a,skip)
  decoderRequire(a.dims.len==2 and w.dims.len==2 and
    a.dims[1]==w.dims[0] and skip.dims == @[a.dims[0],w.dims[1]],
    "Decoder residual projection geometry")
  let (rows,inner,cols)=(a.dims[0],a.dims[1],w.dims[1])
  try:
    if not a.owner.info.isGpu and rows in 1..7 and inner>0 and cols>0:
      var error: ErrorBuffer
      result=outputTensor(a.owner,skip.dims)
      checked(nativeDecoderResidual(a.native,w.native,skip.native,cint(rows),
        cint(inner),cint(cols),addr result.native,addr error[0],csize_t(error.len)),error)
      close(a)
    else:
      let projected=decoderMatmul(a,w)
      try:
        # Preserve the old lifetime: projection input released before add.
        close(a)
        result=add(skip,projected)
      finally: close(projected)
    decoderFinite(result)
  except:
    close(result)
    raise

proc decoderInput(m: OpenClDecoder; x: OpenClTensor; embedded: bool;
                  batchExpected=0; remaining=0): tuple[batch,tokens:int] =
  requireDecoder(m)
  requireTensor(x)
  decoderRequire(x.owner==m.owner,"Decoder input context mismatch")
  decoderRequire(x.dims.len==(if embedded: 3 else: 2),"Decoder input rank")
  let (batch,tokens)=(x.dims[0],x.dims[1])
  decoderRequire(batch>0 and tokens>0 and (batchExpected==0 or batch==batchExpected),
    "Decoder requires nonempty matching batch/chunk")
  let limit=if batchExpected==0: m.config.maxPositions else: remaining
  decoderRequire(tokens<=limit,"Decoder position capacity exceeded")
  decoderRequire(batch<=int(high(cint)) div tokens,"Decoder flattened row count exceeds int32")
  if embedded: decoderRequire(x.dims[2]==m.config.modelDim,"Decoder embedding width")
  let rows=batch*tokens
  discard checkedCount([rows,m.config.modelDim])
  discard checkedCount([rows,m.config.hiddenDim])
  discard checkedCount([rows,m.config.vocabSize])
  (batch,tokens)

proc embedDecoder(m: OpenClDecoder; ids: OpenClTensor; batch,tokens: int): OpenClTensor =
  ## Invalid FP32 IDs are marked NaN by the device BEFORE conversion/indexing.
  var error: ErrorBuffer
  try:
    result=outputTensor(m.owner,[batch*tokens,m.config.modelDim])
    checked(nativeEmbedding(ids.native,m.embedding.native,cint(m.config.vocabSize),
      cint(m.config.modelDim),addr result.native,addr error[0],csize_t(error.len)),error)
    decoderFinite(result)
  except:
    close(result)
    raise

proc decoderBlock(m: OpenClDecoder; l: DecoderLayerDev; x: OpenClTensor;
                  batch,tokens,offset: int; cache: OpenClKvCache): OpenClTensor =
  ## x is [B*T,D]. No layer publishes its cache length.
  let c=m.config
  let hd=c.modelDim div c.queryHeads
  var norm,q,k,v,qh,kh,vh,rq,rk,attended,merged,residual,
      norm2,gate,up,gated: OpenClTensor
  try:
    # x is the checked embedding (or previous checked residual), and
    # norm weights are private finite copies checked at model construction.
    norm=normForward(x,l.norm1,nil,c.epsilon,1,inputsValidated=true)
    let smallRows=batch*tokens<8
    if smallRows:
      # For these row counts matmul would use the plain ordered FMA path.
      # Fuse all projections, head layout and full-head RoPE in one dispatch.
      let triple=fusedDecoderQkv(m,l,norm,batch,tokens,offset)
      rq=triple.q; rk=triple.k; vh=triple.v
      close(norm)
    else:
      # Keep the existing GEMM path for prefill, including tiled dispatch.
      q=decoderMatmul(norm,l.wq)
      k=decoderMatmul(norm,l.wk)
      v=decoderMatmul(norm,l.wv)
      decoderFiniteGroup([q,k,v])
      close(norm)
      qh=takeHeadLayout(q,batch,tokens,c.queryHeads,hd,false)
      kh=takeHeadLayout(k,batch,tokens,c.kvHeads,hd,false)
      vh=takeHeadLayout(v,batch,tokens,c.kvHeads,hd,false)
      rq=ropeOperation(qh,m.rope,offset,false,inputsValidated=true,
                       deferResultValidation=true)
      close(qh)
      rk=ropeOperation(kh,m.rope,offset,false,inputsValidated=true,
                       deferResultValidation=true)
      close(kh)
    # Both paths check all three results BEFORE attention/KV staging.
    if cache==nil:
      attended=attentionForward(rq,rk,vh,true,0,decoderChecks=true)
    else:
      attended=stageKvAttention(cache,rq,rk,vh,decoderChecks=true)
    close(rq); close(rk); close(vh)
    merged=takeHeadLayout(attended,batch,tokens,c.queryHeads,hd,true)
    residual=decoderResidualProjection(merged,l.wo,x)
    norm2=normForward(residual,l.norm2,nil,c.epsilon,1,inputsValidated=true)
    if smallRows:
      gated=fusedDecoderGateUp(m,l,norm2,batch*tokens)
      close(norm2)
    else:
      gate=decoderMatmul(norm2,l.gate)
      up=decoderMatmul(norm2,l.up)
      close(norm2)
      gated=decoderGate(gate,up)
      close(gate); close(up)
    result=decoderResidualProjection(gated,l.down,residual)
  except:
    close(result)
    raise
  finally:
    for t in [norm,q,k,v,qh,kh,vh,rq,rk,attended,merged,residual,
              norm2,gate,up,gated]: close(t)

proc decoderRun(m: OpenClDecoder; x: OpenClTensor; batch,tokens,offset: int;
                embedded: bool; caches: openArray[OpenClKvCache]): OpenClTensor =
  var hidden,normal,logits: OpenClTensor
  try:
    if embedded:
      decoderFinite(x)
      hidden=reshapeCopy(x,[batch*tokens,m.config.modelDim])
    else:
      hidden=embedDecoder(m,x,batch,tokens)
    for i,l in m.layers:
      let cache=if caches.len==0: OpenClKvCache(nil) else: caches[i]
      let next=decoderBlock(m,l,hidden,batch,tokens,offset,cache)
      close(hidden)
      hidden=next
    normal=normForward(hidden,m.finalNorm,nil,m.config.epsilon,1,inputsValidated=true)
    close(hidden)
    logits=decoderMatmul(normal,m.lmHead)
    close(normal)
    decoderFinite(logits)
    # Own the only handle. Retag the fresh logits without a vocabulary-sized
    # device copy. Host shape allocation still precedes the session commit.
    result=takeOwnedShape(logits,[batch,tokens,m.config.vocabSize])
  except:
    close(result)
    raise
  finally:
    close(hidden); close(normal); close(logits)

proc predict*(m: OpenClDecoder; ids: OpenClTensor): OpenClTensor =
  ## Exact integer FP32 token IDs [B,T], returns raw resident logits [B,T,V].
  let (batch,tokens)=decoderInput(m,ids,false)
  decoderRun(m,ids,batch,tokens,0,false,[])

proc predict*(m: OpenClDecoder; ids: Tensor): Tensor =
  requireDecoder(m)
  let x=toDevice(m.owner,ids)
  var y: OpenClTensor
  try:
    y=predict(m,x)
    result=toCpu(y)
  finally:
    close(y); close(x)

proc predictEmbeddings*(m: OpenClDecoder; x: OpenClTensor): OpenClTensor =
  ## Bypass token lookup, supply detached resident [B,T,D] embeddings.
  let (batch,tokens)=decoderInput(m,x,true)
  decoderRun(m,x,batch,tokens,0,true,[])

proc close*(s: OpenClDecoderSession) =
  if s==nil: return
  for cache in s.caches: close(cache)
  s.caches.setLen(0)
  s.model=nil
  s.committed=0

proc newOpenClDecoderSession*(m: OpenClDecoder; batch,capacity: int): OpenClDecoderSession =
  requireDecoder(m)
  decoderRequire(batch>0 and batch<=int(high(cint)) and capacity>0 and
    capacity<=m.config.maxPositions,"Invalid decoder session capacity/batch")
  let c=m.config
  discard checkedCount([batch,c.kvHeads,capacity,c.modelDim div c.queryHeads])
  result=OpenClDecoderSession(model:m,batch:batch,capacity:capacity,
    caches:newSeq[OpenClKvCache](m.layers.len))
  try:
    for i in 0..<result.caches.len:
      result.caches[i]=newOpenClKvCache(m.owner,batch,c.kvHeads,capacity,
                                       c.modelDim div c.queryHeads)
  except:
    close(result)
    raise

proc requireDecoderSession(s: OpenClDecoderSession) =
  decoderRequire(s!=nil and s.model!=nil,"Decoder session is nil or closed")
  requireDecoder(s.model)
  decoderRequire(s.caches.len==s.model.layers.len,"Invalid decoder cache count")
  for cache in s.caches:
    requireCache(cache)
    decoderRequire(cache.committed==s.committed,"Decoder caches out of sync")

proc decoderLength*(s: OpenClDecoderSession): int =
  requireDecoderSession(s)
  s.committed

proc decoderCapacity*(s: OpenClDecoderSession): int =
  requireDecoderSession(s)
  s.capacity

proc resetDecoderSession*(s: OpenClDecoderSession) =
  requireDecoderSession(s)
  for cache in s.caches: cache.committed=0
  s.committed=0

proc decoderCacheSnapshot*(s: OpenClDecoderSession; layerIndex: int):
    tuple[key,value:OpenClTensor] =
  requireDecoderSession(s)
  decoderRequire(layerIndex>=0 and layerIndex<s.caches.len,"Invalid decoder layer index")
  kvCacheSnapshot(s.caches[layerIndex])

proc decodeChunk(s: OpenClDecoderSession; x: OpenClTensor; embedded: bool): OpenClTensor =
  requireDecoderSession(s)
  let (batch,tokens)=decoderInput(s.model,x,embedded,s.batch,s.capacity-s.committed)
  let next=s.committed+tokens
  # decoderRun may write uncommitted tails in ALL layers but never publishes
  # them. Final result allocation and finite validation must succeed first.
  result=decoderRun(s.model,x,batch,tokens,s.committed,embedded,s.caches)
  # Exclusive access required; no allocations or fallible commands in commit.
  for cache in s.caches: cache.committed=next
  s.committed=next

proc decode*(s: OpenClDecoderSession; ids: OpenClTensor): OpenClTensor =
  ## Prefill or incremental nonempty token chunk, all layers commit together.
  decodeChunk(s,ids,false)

proc decodeEmbeddings*(s: OpenClDecoderSession; x: OpenClTensor): OpenClTensor =
  decodeChunk(s,x,true)

proc nativeGreedyLast(x: ptr NativeBuffer; batch,tokens,vocab: cint;
    y: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_greedy_last",header:decoderHeader,raises:[].}

proc greedyNextTokens*(logits: OpenClTensor): OpenClTensor =
  ## Resident [B,T,V] -> [B,1] exact FP32 token IDs. Only the final token
  ## row of each batch participates. Ties choose the lowest index.
  ## Nonfinite values in any selected row fail; earlier rows are ignored.
  requireTensor(logits)
  decoderRequire(logits.dims.len==3,"Greedy selection requires [B,T,V]")
  let (b,t,v)=(logits.dims[0],logits.dims[1],logits.dims[2])
  decoderRequire(b>0 and t>0 and v>0 and v<=16777216,"Invalid greedy logits geometry")
  var error: ErrorBuffer
  try:
    result=outputTensor(logits.owner,[b,1])
    checked(nativeGreedyLast(logits.native,cint(b),cint(t),cint(v),
      addr result.native,addr error[0],csize_t(error.len)),error)
    requireFinite(result)
  except:
    close(result)
    raise
