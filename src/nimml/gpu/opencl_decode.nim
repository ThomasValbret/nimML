## Fixed-capacity resident KV decode and reusable RoPE tables.
## Exclusive access to a cache is required, as for existing model sessions.
const decodeHeader = currentSourcePath().parentDir / "../backend/opencl/decode.h"
type
  OpenClRopeLayout* = enum oclRopeAdjacent, oclRopeRotateHalf
  OpenClRope* = ref object
    table: OpenClTensor
    rotaryWidth, positions: int
    layout: OpenClRopeLayout
  OpenClKvCache* = ref object
    owner: OpenClContext
    keys, values: OpenClTensor
    batch, heads, capacity, width, committed: int

proc nativeKvCreate(ctx: ptr NativeContext; batch,heads,capacity,width: cint;
    k,v: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_kv_create",header:decodeHeader,raises:[].}
proc nativeKvStep(q,nk,nv,k,v: ptr NativeBuffer; spec: ptr NativeAttentionSpec;
    capacity: cint; output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_kv_step",header:decodeHeader,raises:[].}
proc nativeDecoderKvStep(q,nk,nv,k,v: ptr NativeBuffer; spec: ptr NativeAttentionSpec;
    capacity: cint; output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_prefill_kv_step4",header:decodeHeader,raises:[].}

proc nativeKvSnapshot(k,v: ptr NativeBuffer; batch,heads,capacity,width,length: cint;
    outK,outV: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_kv_snapshot",header:decodeHeader,raises:[].}
proc nativeRope(x,table: ptr NativeBuffer; batch,heads,tokens,width,rotaryDim,
    positions,offset,layout,inverse: cint; output: ptr ptr NativeBuffer;
    err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_rope",header:decodeHeader,raises:[].}

proc close*(r: OpenClRope) =
  if r == nil: return
  close(r.table)
  r.table=nil

proc newOpenClRope*(ctx: OpenClContext; rotaryDim,maxPositions: int;
    base=10000.0; layout=oclRopeAdjacent; maxTableBytes=64*1024*1024): OpenClRope =
  ## Classic RoPE only, table generated once in host FP64 and uploaded as FP32.
  ## Bounded temporary host allocation. No per-token sin/cos uploads.
  requireContext(ctx)
  if rotaryDim<=0 or rotaryDim>int(high(cint)) or rotaryDim mod 2!=0 or maxPositions<=0 or
      maxPositions>int(high(cint)) or
      classify(base) in {fcNan,fcInf,fcNegInf} or base<=1.0 or maxTableBytes<=0:
    raise newException(OpenClError,"Invalid RoPE configuration")
  let dims=[maxPositions,rotaryDim div 2,2]
  let count=checkedCount(dims)
  if count>maxTableBytes div sizeof(float32):
    raise newException(OpenClMemoryError,"RoPE table exceeds host allocation limit")
  let host=empty(dims)
  for j in 0..<rotaryDim div 2:
    let freq=1.0/pow(base,2.0*float64(j)/float64(rotaryDim))
    for pos in 0..<maxPositions:
      let angle=float64(pos)*freq
      let i=(pos*(rotaryDim div 2)+j)*2
      host.basePtr[i]=float32(cos(angle))
      host.basePtr[i+1]=float32(sin(angle))
  result=OpenClRope(rotaryWidth:rotaryDim,positions:maxPositions,layout:layout)
  try:
    result.table=toDevice(ctx,host)
    requireFinite(result.table)
  except:
    close(result)
    raise

proc ropeOperation(x: OpenClTensor; r: OpenClRope; positionOffset: int;
                   inverse: bool; inputsValidated=false;
                   deferResultValidation=false): OpenClTensor =
  if r == nil: raise newException(OpenClError,"Nil RoPE table")
  requirePair(x,r.table)
  if x.dims.len!=4 or x.dims[1]<=0 or x.dims[3]<r.rotaryWidth or
      positionOffset<0 or positionOffset>r.positions or
      x.dims[2]>r.positions-positionOffset:
    raise newException(OpenClError,"Invalid RoPE shape or position range")
  # Private decoder may reuse its finite Q/K projection proof. It must
  # validate all rotated Q/K/V together BEFORE attention reads or stages KV.
  if not inputsValidated: requireFinite(x)
  var error: ErrorBuffer
  try:
    result=outputTensor(x.owner,x.dims)
    checked(nativeRope(x.native,r.table.native,cint(x.dims[0]),cint(x.dims[1]),
      cint(x.dims[2]),cint(x.dims[3]),cint(r.rotaryWidth),cint(r.positions),
      cint(positionOffset),cint(ord(r.layout)),cint(ord(inverse)),addr result.native,
      addr error[0],csize_t(error.len)),error)
    if not deferResultValidation: requireFinite(result)
  except:
    close(result)
    raise

proc rotaryEmbedding*(x: OpenClTensor; r: OpenClRope; positionOffset=0): OpenClTensor =
  ## [B,H,T,D], rotate only first rotaryDim features; remaining features copied.
  ropeOperation(x,r,positionOffset,false)

proc rotaryEmbeddingBackward*(upstream: OpenClTensor; r: OpenClRope;
                              positionOffset=0): OpenClTensor =
  ## Transpose of the same stored FP32 rotation. Table is not trainable.
  ropeOperation(upstream,r,positionOffset,true)

proc requireCache(c: OpenClKvCache) =
  if c==nil or c.owner==nil:
    raise newException(OpenClError,"KV cache is nil or closed")
  requireContext(c.owner)
  requirePair(c.keys,c.values)

proc close*(c: OpenClKvCache) =
  if c==nil: return
  close(c.keys); close(c.values)
  c.keys=nil; c.values=nil; c.owner=nil
  c.committed=0

proc newOpenClKvCache*(ctx: OpenClContext; batch,kvHeads,capacity,headDim: int):
    OpenClKvCache =
  ## Inference-only private fixed-capacity storage. No host-sized zero upload.
  requireContext(ctx)
  for d in [batch,kvHeads,capacity,headDim]:
    if d<=0 or d>int(high(cint)):
      raise newException(OpenClError,"KV geometry must fit positive int32")
  let dims=[batch,kvHeads,capacity,headDim]
  discard checkedCount(dims)
  result=OpenClKvCache(owner:ctx,batch:batch,heads:kvHeads,capacity:capacity,width:headDim)
  var error: ErrorBuffer
  try:
    result.keys=outputTensor(ctx,dims)
    result.values=outputTensor(ctx,dims)
    checked(nativeKvCreate(ctx.native,cint(batch),cint(kvHeads),cint(capacity),
      cint(headDim),addr result.keys.native,addr result.values.native,
      addr error[0],csize_t(error.len)),error)
  except:
    close(result)
    raise

proc kvLength*(c: OpenClKvCache): int =
  requireCache(c)
  c.committed

proc kvCapacity*(c: OpenClKvCache): int =
  requireCache(c)
  c.capacity

proc resetKvCache*(c: OpenClKvCache) =
  ## Logical reset only; no secure erasure. Old tail stays private.
  requireCache(c)
  c.committed=0

proc stageKvAttention(c: OpenClKvCache; q,k,v: OpenClTensor;
                      decoderChecks=false): OpenClTensor =
  ## Private staging: writes only the uncommitted suffix, never advances
  ## committed. The caller must exclusively own the cache across the step.
  requireCache(c)
  var spec=attentionSpec(q,k,v,true,0)
  let tokens=q.dims[2]
  if q.owner!=c.owner or q.dims[0]!=c.batch or q.dims[3]!=c.width or
      k.dims[1]!=c.heads or tokens<=0 or k.dims[2]!=tokens or
      tokens>c.capacity-c.committed:
    raise newException(OpenClError,"Invalid KV chunk or capacity exceeded")
  if decoderChecks: decoderFiniteGroup([q,k,v])
  else: requireFiniteGroup([q,k,v])
  let next=c.committed+tokens
  spec.keys=cint(next)
  spec.query_offset=cint(c.committed)
  var error: ErrorBuffer
  try:
    result=outputTensor(c.owner,q.dims)
    let forward=if decoderChecks and not c.owner.info.isGpu: nativeDecoderKvStep
                else: nativeKvStep
    checked(forward(q.native,k.native,v.native,c.keys.native,c.values.native,
      addr spec,cint(c.capacity),addr result.native,addr error[0],
      csize_t(error.len)),error)
    if decoderChecks: decoderFinite(result)
    else: requireFinite(result)
  except:
    close(result)
    raise

proc appendAndAttend*(c: OpenClKvCache; q,k,v: OpenClTensor): OpenClTensor =
  ## Same projected chunk for Q/K/V. Advance only after successful staging.
  result=stageKvAttention(c,q,k,v)
  c.committed+=q.dims[2]

proc kvCacheSnapshot*(c: OpenClKvCache): tuple[key,value: OpenClTensor] =
  ## Independent, compact DEVICE snapshot of committed prefix, not live views.
  requireCache(c)
  let dims=[c.batch,c.heads,c.committed,c.width]
  var error: ErrorBuffer
  try:
    result.key=outputTensor(c.owner,dims)
    result.value=outputTensor(c.owner,dims)
    checked(nativeKvSnapshot(c.keys.native,c.values.native,cint(c.batch),cint(c.heads),
      cint(c.capacity),cint(c.width),cint(c.committed),addr result.key.native,
      addr result.value.native,addr error[0],csize_t(error.len)),error)
  except:
    close(result.key); close(result.value)
    raise
