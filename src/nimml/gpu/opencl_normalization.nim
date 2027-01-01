## FP32 last-axis LayerNorm / RMSNorm with manual VJP.
## All operands remain on their selected device, except finite flags.
const normHeader = currentSourcePath().parentDir / "../backend/opencl/normalization.h"
type
  OpenClNormGrads* = object
    input*, scale*, bias*: OpenClTensor ## bias is nil for RMSNorm.

proc nativeNormPrepare(x: ptr NativeBuffer; rows,width,mode: cint; eps: float32;
    z,inv: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_norm_prepare",header:normHeader,raises:[].}
proc nativeNormAffine(z,scale,bias: ptr NativeBuffer; rows,width,mode: cint;
    y: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_norm_affine",header:normHeader,raises:[].}
proc nativeNormBackward(z,inv,scale,upstream: ptr NativeBuffer; rows,width,mode: cint;
    dx,ds,db: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_norm_backward",header:normHeader,raises:[].}

proc nativeDecoderRmsAffine(x,scale: ptr NativeBuffer; rows,width: cint;
    eps: float32; y: ptr ptr NativeBuffer; err: ptr char; cap: csize_t): cint
  {.cdecl,importc:"nml_cl_decoder_rms_affine",header:normHeader,raises:[].}

proc close*(g: OpenClNormGrads) =
  close(g.input)
  close(g.scale)
  close(g.bias)

proc normShape(x,scale: OpenClTensor; epsilon: float32): tuple[rows,width: int] =
  requirePair(x,scale)
  if x.dims.len notin {2,3} or x.dims[^1]<=0 or scale.dims != @[x.dims[^1]]:
    raise newException(OpenClError,"OpenCL normalization requires [N,D] or [B,T,D] and scale [D]")
  if classify(epsilon) in {fcNan,fcInf,fcNegInf} or epsilon<=0:
    raise newException(OpenClError,"Normalization epsilon must be finite and positive FP32")
  result.width=x.dims[^1]
  result.rows=x.count div result.width
  if result.rows>int(high(cint)):
    raise newException(OpenClError,"Normalization row count exceeds int32")

proc normPrepare(x: OpenClTensor; rows,width,mode: int; epsilon: float32;
                 validateResult=true): tuple[z,inv: OpenClTensor] =
  var error: ErrorBuffer
  try:
    result.z=outputTensor(x.owner,x.dims)
    result.inv=outputTensor(x.owner,[rows])
    checked(nativeNormPrepare(x.native,cint(rows),cint(width),cint(mode),epsilon,
      addr result.z.native,addr result.inv.native,addr error[0],csize_t(error.len)),error)
    if validateResult: requireFiniteGroup([result.z,result.inv])
  except:
    close(result.z)
    close(result.inv)
    raise

proc normForward(x,scale,bias: OpenClTensor; epsilon: float32; mode: int;
                 inputsValidated=false): OpenClTensor =
  let (rows,width)=normShape(x,scale,epsilon)
  if mode==0:
    requirePair(x,bias)
    if bias.dims!=scale.dims:
      raise newException(OpenClError,"Normalization bias shape mismatch")
    if not inputsValidated: requireFiniteGroup([x,scale,bias])
  elif not inputsValidated: requireFiniteGroup([x,scale])
  # The private CPU decoder can fuse RMS preparation and affine for small
  # row counts. The kernel checks the inverse and normalized intermediate,
  # marking invalid rows/coefficients NaN; the output is checked before use.
  # Public norm, backward, GPU, and larger geometries stay unchanged.
  if inputsValidated and mode==1 and not x.owner.info.isGpu and
      rows in 1..7 and width<=4096:
    var error: ErrorBuffer
    try:
      result=outputTensor(x.owner,x.dims)
      checked(nativeDecoderRmsAffine(x.native,scale.native,cint(rows),cint(width),
        epsilon,addr result.native,addr error[0],csize_t(error.len)),error)
      decoderFinite(result)
      return
    except:
      close(result)
      raise
  # Only the private immutable decoder reuses a finite input proof.
  # Affine uses fixed validated geometry, not data-dependent indexing.
  # Its output AND both statistics are still checked before publication.
  let p=normPrepare(x,rows,width,mode,epsilon,validateResult=not inputsValidated)
  var error: ErrorBuffer
  try:
    result=outputTensor(x.owner,x.dims)
    let b=if mode==0: bias.native else: nil
    checked(nativeNormAffine(p.z.native,scale.native,b,cint(rows),cint(width),cint(mode),
      addr result.native,addr error[0],csize_t(error.len)),error)
    if inputsValidated: decoderFiniteGroup([p.z,p.inv,result])
    else: requireFinite(result)
  except:
    close(result)
    raise
  finally:
    close(p.z)
    close(p.inv)

proc layerNorm*(x,scale,bias: OpenClTensor; epsilon=1e-5'f32): OpenClTensor =
  ## Population variance over the last dimension, learned scale and bias.
  normForward(x,scale,bias,epsilon,0)

proc rmsNorm*(x,scale: OpenClTensor; epsilon=1e-5'f32): OpenClTensor =
  ## Mean square over the last dimension, learned scale, no bias.
  normForward(x,scale,nil,epsilon,1)

proc normBackward(x,scale,upstream: OpenClTensor; epsilon: float32; mode: int): OpenClNormGrads =
  let (rows,width)=normShape(x,scale,epsilon)
  sameShape(x,upstream)
  requireFiniteGroup([x,scale,upstream])
  let p=normPrepare(x,rows,width,mode,epsilon)
  var error: ErrorBuffer
  var unusedBias: ptr NativeBuffer
  try:
    result.input=outputTensor(x.owner,x.dims)
    result.scale=outputTensor(x.owner,[width])
    if mode==0: result.bias=outputTensor(x.owner,[width])
    let bp=if mode==0: addr result.bias.native else: addr unusedBias
    checked(nativeNormBackward(p.z.native,p.inv.native,scale.native,upstream.native,
      cint(rows),cint(width),cint(mode),addr result.input.native,addr result.scale.native,
      bp,addr error[0],csize_t(error.len)),error)
    if mode==0: requireFiniteGroup([result.input,result.scale,result.bias])
    else: requireFiniteGroup([result.input,result.scale])
  except:
    close(result)
    raise
  finally:
    close(p.z)
    close(p.inv)

proc layerNormBackward*(x,scale,upstream: OpenClTensor; epsilon=1e-5'f32): OpenClNormGrads =
  ## Recompute statistics from unchanged forward input and scale.
  ## Gradients sum over all leading rows. No implicit averaging.
  normBackward(x,scale,upstream,epsilon,0)

proc rmsNormBackward*(x,scale,upstream: OpenClTensor; epsilon=1e-5'f32): OpenClNormGrads =
  ## Recompute statistics; result.bias is nil.
  normBackward(x,scale,upstream,epsilon,1)
