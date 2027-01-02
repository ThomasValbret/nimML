## Resident scaled dot-product attention for projected FP32 Q/K/V.
## Manual VJP, no persistent attention matrix or mutable forward cache.
const attentionHeader = currentSourcePath().parentDir / "../backend/opencl/attention.h"
type
  NativeAttentionSpec {.importc:"nml_cl_attention_spec",bycopy,header:attentionHeader.} = object
    batch,query_heads,kv_heads,queries,keys,width,causal,query_offset: cint
    scale: float32
  OpenClAttentionGrads* = object
    query*, key*, value*: OpenClTensor

proc nativeAttention(q,k,v: ptr NativeBuffer; spec: ptr NativeAttentionSpec;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_attention",header:attentionHeader,raises:[].}
proc nativeDecoderAttention(q,k,v: ptr NativeBuffer; spec: ptr NativeAttentionSpec;
    output: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_prefill_attention4",header:attentionHeader,raises:[].}

proc nativeAttentionBackward(q,k,v,g: ptr NativeBuffer; spec: ptr NativeAttentionSpec;
    dq,dk,dv: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_attention_backward",header:attentionHeader,raises:[].}

proc close*(g: OpenClAttentionGrads) =
  close(g.query)
  close(g.key)
  close(g.value)

proc attentionSpec(q,k,v: OpenClTensor; causal: bool; queryOffset: int): NativeAttentionSpec =
  requirePair(q,k)
  requirePair(q,v)
  if q.dims.len!=4 or k.dims.len!=4 or v.dims!=k.dims:
    raise newException(OpenClError,"Attention requires Q [B,Hq,Tq,D], K/V [B,Hkv,Tk,D]")
  let (batch,hq,tq,width)=(q.dims[0],q.dims[1],q.dims[2],q.dims[3])
  let hkv=k.dims[1]
  let tk=k.dims[2]
  if k.dims[0]!=batch or k.dims[3]!=width or width<=0 or hq<=0 or hkv<=0 or
      hq mod hkv!=0 or (tq>0 and tk==0):
    raise newException(OpenClError,"Invalid attention batch/head/token geometry")
  if queryOffset<0 or queryOffset>int(high(cint)) or
      (not causal and queryOffset!=0) or
      (causal and (queryOffset>tk or tq>tk-queryOffset)):
    raise newException(OpenClError,"Invalid causal attention query offset")
  result=NativeAttentionSpec(batch:cint(batch),query_heads:cint(hq),
    kv_heads:cint(hkv),queries:cint(tq),keys:cint(tk),width:cint(width),
    causal:cint(ord(causal)),query_offset:cint(queryOffset),
    scale:float32(1.0/sqrt(float64(width))))

proc attentionForward(q,k,v: OpenClTensor; causal:bool; queryOffset:int;
                      decoderChecks=false): OpenClTensor =
  var spec=attentionSpec(q,k,v,causal,queryOffset)
  if decoderChecks: decoderFiniteGroup([q,k,v])
  else: requireFiniteGroup([q,k,v])
  var error: ErrorBuffer
  try:
    result=outputTensor(q.owner,q.dims)
    let forward=if decoderChecks and not q.owner.info.isGpu: nativeDecoderAttention
                else: nativeAttention
    checked(forward(q.native,k.native,v.native,addr spec,
      addr result.native,addr error[0],csize_t(error.len)),error)
    if decoderChecks: decoderFinite(result)
    else: requireFinite(result)
  except:
    close(result)
    raise

proc scaledDotProductAttention*(q,k,v: OpenClTensor; causal=false;
                               queryOffset=0): OpenClTensor =
  ## Output shape Q. K and V share heads and width; Hq divisible by Hkv.
  ## Noncausal rectangular or causal prefix with explicit query position offset.
  ## All inputs/results finite; only scalar flags cross the host boundary.
  attentionForward(q,k,v,causal,queryOffset)

proc scaledDotProductAttentionBackward*(q,k,v,upstream: OpenClTensor; causal=false;
                                       queryOffset=0): OpenClAttentionGrads =
  ## Recompute statistics from unchanged Q/K/V and mask geometry.
  ## Gradients sum contributions (including grouped heads); no implicit mean.
  var spec=attentionSpec(q,k,v,causal,queryOffset)
  sameShape(q,upstream)
  requireFiniteGroup([q,k,v])
  requireFinite(upstream)
  var error: ErrorBuffer
  try:
    result.query=outputTensor(q.owner,q.dims)
    result.key=outputTensor(q.owner,k.dims)
    result.value=outputTensor(q.owner,v.dims)
    checked(nativeAttentionBackward(q.native,k.native,v.native,upstream.native,
      addr spec,addr result.query.native,addr result.key.native,addr result.value.native,
      addr error[0],csize_t(error.len)),error)
    requireFiniteGroup([result.query,result.key,result.value])
  except:
    close(result)
    raise
