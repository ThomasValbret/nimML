## Additive FP64 differentiable primitives. Values and adjoints remain F64;
## existing F32 operation implementations and graph scheduler are unchanged.
## Use explicit castTracked at dtype boundaries. Views hold storage directly.
import std/math
import ../core/[tensor, autograd, broadcast]
import ./typed_reduce

type Binary64 = enum opAdd,opSub,opMul,opDiv
type Unary64 = enum opExp,opLog,opTanh,opRelu,opSigmoid

proc checkedBroadcast(a,b: TensorF64): seq[int] =
  checkTensor(a)
  checkTensor(b)
  let n = max(a.shape.len,b.shape.len)
  result = newSeq[int](n)
  for i in 0..<n:
    let ai=i+a.shape.len-n
    let bi=i+b.shape.len-n
    let x=if ai>=0: a.shape[ai] else: 1
    let y=if bi>=0: b.shape[bi] else: 1
    if x!=y and x!=1 and y!=1:
      raise newException(TensorError,"FP64 elementwise: incompatible broadcast")
    result[i]=if x==1: y else: x

proc binary(a,b: TensorF64; op: static Binary64): TensorF64 =
  let sh=checkedBroadcast(a,b)
  let aa=unsafeBroadcastTo(a,sh)
  let bb=unsafeBroadcastTo(b,sh)
  result=emptyOf[float64](sh)
  let dst=result.basePtr
  template evaluate(x,y: float64): float64 =
    when op==opAdd: x+y
    elif op==opSub: x-y
    elif op==opMul: x*y
    else: x/y
  if aa.isContiguous and bb.isContiguous:
    let pa=aa.basePtr
    let pb=bb.basePtr
    for i in 0..<result.numel: dst[i]=evaluate(pa[i],pb[i])
  else:
    var ca=newTensorReadCursor(aa)
    var cb=newTensorReadCursor(bb)
    for i in 0..<result.numel:
      let x=nextTensorValue(ca)
      let y=nextTensorValue(cb)
      dst[i]=evaluate(x,y)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa=a; let pb=b
    # Raw operand views own storage, no graph links or full broadcast copy.
    makeOp(result,@[a,b],proc(g: TensorF64) {.gcsafe.} =
      if pa.requiresGrad:
        when op==opAdd or op==opSub:
          addGrad(pa,unbroadcast(g.detach,pa.shape))
        else:
          let ga=emptyOf[float64](sh)
          var cg=newTensorReadCursor(g)
          var cv=newTensorReadCursor(bb)
          for i in 0..<ga.numel:
            let v=nextTensorValue(cv)
            ga.basePtr[i]=(when op==opMul: nextTensorValue(cg)*v
                           else: nextTensorValue(cg)/v)
          addGrad(pa,unbroadcast(ga,pa.shape))
      if pb.requiresGrad:
        when op==opAdd:
          addGrad(pb,unbroadcast(g.detach,pb.shape))
        else:
          let gb=emptyOf[float64](sh)
          var cg=newTensorReadCursor(g)
          when op==opMul or op==opDiv:
            var cu=newTensorReadCursor(aa)
          when op==opDiv:
            var cv=newTensorReadCursor(bb)
          for i in 0..<gb.numel:
            let dy=nextTensorValue(cg)
            when op==opSub: gb.basePtr[i]= -dy
            elif op==opMul: gb.basePtr[i]=dy*nextTensorValue(cu)
            else:
              let x=nextTensorValue(cu)
              let y=nextTensorValue(cv)
              gb.basePtr[i]= -(dy/y)*(x/y)
          addGrad(pb,unbroadcast(gb,pb.shape)))

proc add*(a,b: TensorF64): TensorF64 = binary(a,b,opAdd)
proc sub*(a,b: TensorF64): TensorF64 = binary(a,b,opSub)
proc mul*(a,b: TensorF64): TensorF64 = binary(a,b,opMul)
proc divide*(a,b: TensorF64): TensorF64 = binary(a,b,opDiv)
proc `+`*(a,b: TensorF64): TensorF64 {.inline.} = add(a,b)
proc `-`*(a,b: TensorF64): TensorF64 {.inline.} = sub(a,b)
proc `*`*(a,b: TensorF64): TensorF64 {.inline.} = mul(a,b)
proc `/`*(a,b: TensorF64): TensorF64 {.inline.} = divide(a,b)

proc scale*(a: TensorF64; s: float64): TensorF64 =
  checkTensor(a)
  result=emptyOf[float64](a.shape)
  if a.isContiguous:
    let pa=a.basePtr
    let pd=result.basePtr
    for i in 0..<result.numel: pd[i]=pa[i]*s
  else:
    var c=newTensorReadCursor(a)
    for i in 0..<result.numel: result.basePtr[i]=nextTensorValue(c)*s
  if isGradEnabled() and a.requiresGrad:
    let p=a
    makeOp(result,@[a],proc(g: TensorF64) {.gcsafe.} =
      let dx=emptyOf[float64](g.shape)
      var cg=newTensorReadCursor(g)
      for i in 0..<dx.numel: dx.basePtr[i]=nextTensorValue(cg)*s
      addGrad(p,dx))
proc `*`*(a: TensorF64; s: float64): TensorF64 {.inline.} = scale(a,s)
proc `*`*(s: float64; a: TensorF64): TensorF64 {.inline.} = scale(a,s)
proc `-`*(a: TensorF64): TensorF64 {.inline.} = scale(a,-1.0)

proc unary(a: TensorF64; op: static Unary64): TensorF64 =
  checkTensor(a)
  result=emptyOf[float64](a.shape)
  var c=newTensorReadCursor(a)
  for i in 0..<result.numel:
    let x=nextTensorValue(c)
    when op==opExp: result.basePtr[i]=math.exp(x)
    elif op==opLog: result.basePtr[i]=math.ln(x)
    elif op==opTanh: result.basePtr[i]=math.tanh(x)
    elif op==opRelu: result.basePtr[i]=if x<=0.0: 0.0 else: x
    else:
      if x>=0: result.basePtr[i]=1.0/(1.0+math.exp(-x))
      else:
        let z=math.exp(x)
        result.basePtr[i]=z/(1.0+z)
  if isGradEnabled() and a.requiresGrad:
    let p=a
    # Capture storage-only output, not the result node (no self-cycle).
    let y=result.detach
    makeOp(result,@[a],proc(g: TensorF64) {.gcsafe.} =
      let dx=emptyOf[float64](g.shape)
      var cg=newTensorReadCursor(g)
      when op==opLog:
        var cx=newTensorReadCursor(p)
      for i in 0..<dx.numel:
        let dy=nextTensorValue(cg)
        let v=y.basePtr[i]
        dx.basePtr[i]=(when op==opExp: dy*v
                       elif op==opLog: dy/nextTensorValue(cx)
                       elif op==opTanh: dy*(1.0-v*v)
                       elif op==opRelu: (if v>0: dy else: 0.0)
                       else: dy*v*(1.0-v))
      addGrad(p,dx))

proc exp*(a: TensorF64): TensorF64 = unary(a,opExp)
proc log*(a: TensorF64): TensorF64 = unary(a,opLog)
proc tanh*(a: TensorF64): TensorF64 = unary(a,opTanh)
proc relu*(a: TensorF64): TensorF64 = unary(a,opRelu)
proc sigmoid*(a: TensorF64): TensorF64 = unary(a,opSigmoid)

proc sumT*(a: TensorF64): TensorF64 =
  result=fullOf[float64]([1],sumAs(a.detach,float64))
  if isGradEnabled() and a.requiresGrad:
    let p=a
    makeOp(result,@[a],proc(g: TensorF64) {.gcsafe.} =
      addGrad(p,fullOf[float64](p.shape,g.basePtr[0])))

proc meanT*(a: TensorF64): TensorF64 =
  checkTensor(a)
  if a.numel==0: raise newException(TensorError,"FP64 mean of empty tensor")
  scale(sumT(a),1.0/float64(a.numel))

proc dotT*(a,b: TensorF64): TensorF64 =
  checkTensor(a)
  checkTensor(b)
  if a.shape!=b.shape: raise newException(TensorError,"FP64 dotT: shape mismatch")
  result=fullOf[float64]([1],dotAs(a.detach,b.detach,float64))
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa=a; let pb=b
    makeOp(result,@[a,b],proc(g: TensorF64) {.gcsafe.} =
      if pa.requiresGrad: addGrad(pa,scale(pb.detach,g.basePtr[0]))
      if pb.requiresGrad: addGrad(pb,scale(pa.detach,g.basePtr[0])))

proc transposeT*(a: TensorF64): TensorF64 = a.transpose.contiguous
proc reshapeT*(a: TensorF64; sh: openArray[int]): TensorF64 = a.contiguous.reshape(sh)

proc mm*(a,b: TensorF64): TensorF64 =
  # The raw strict typed GEMM dispatch (lot 47) reads strided operands.
  result=matmulAs(a.detach,b.detach,float64,float64,float64)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa=a; let pb=b
    makeOp(result,@[a,b],proc(g: TensorF64) {.gcsafe.} =
      if pa.requiresGrad:
        addGrad(pa,matmulAs(g.detach,unsafeTranspose(pb.detach),float64,float64,float64))
      if pb.requiresGrad:
        addGrad(pb,matmulAs(unsafeTranspose(pa.detach),g.detach,float64,float64,float64)))

proc mv*(a,b: TensorF64): TensorF64 =
  result=matvecAs(a.detach,b.detach,float64,float64,float64)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa=a; let pb=b
    makeOp(result,@[a,b],proc(g: TensorF64) {.gcsafe.} =
      if pa.requiresGrad:
        let col=g.detach.contiguous.reshape([g.numel,1])
        let row=pb.detach.contiguous.reshape([1,pb.numel])
        addGrad(pa,matmulAs(col,row,float64,float64,float64))
      if pb.requiresGrad:
        addGrad(pb,matvecAs(unsafeTranspose(pa.detach),g.detach,float64,float64,float64)))
