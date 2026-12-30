## Actual OpenCL execution against independent ordered FP64 scalar loops.
import std/[math,os,json]
import nimml/core/tensor
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc values(t: Tensor): seq[float64] =
  let c=t.contiguous
  result=newSeq[float64](c.numel)
  for i in 0..<result.len: result[i]=float64(c.basePtr[i])

proc fixture(shape: openArray[int]; salt=0): Tensor =
  result=empty(shape)
  for i in 0..<result.numel: result.basePtr[i]=float32((i*7+salt) mod 29-14)/32'f32

proc check(actual: Tensor; expected: seq[float64]; atol=4e-5; rtol=3e-4) =
  doAssert actual.numel == expected.len
  let a=values(actual)
  for i in 0..<a.len:
    doAssert classify(a[i]) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(a[i]-expected[i]) <= atol+rtol*abs(expected[i]),
      "coefficient " & $i & ": " & $a[i] & " vs " & $expected[i]

proc exact(a,b: Tensor) =
  doAssert a.shape == b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i]) == cast[uint32](bc.basePtr[i])

type Reference = object
  output,inputGrad,weightGrad,biasGrad: seq[float64]
  shape: seq[int]

proc oracle(x,w,b,g: seq[float64]; xs,ws: seq[int]; c: OpenClConv2dConfig): Reference =
  let (batch,ci,h,width)=(xs[0],xs[1],xs[2],xs[3])
  let (co,perGroup,kh,kw)=(ws[0],ws[1],ws[2],ws[3])
  let oh=(h+2*c.paddingH-c.dilationH*(kh-1)-1) div c.strideH+1
  let ow=(width+2*c.paddingW-c.dilationW*(kw-1)-1) div c.strideW+1
  result.shape = @[batch,co,oh,ow]
  result.output=newSeq[float64](batch*co*oh*ow)
  result.inputGrad=newSeq[float64](x.len)
  result.weightGrad=newSeq[float64](w.len)
  result.biasGrad=newSeq[float64](co)
  for n in 0..<batch:
    for o in 0..<co:
      let group=o div (co div c.groups)
      for u in 0..<oh:
        for v in 0..<ow:
          let yi=((n*co+o)*oh+u)*ow+v
          let upstream=if g.len == 0: 0.0 else: g[yi]
          if b.len > 0: result.output[yi]=b[o]
          result.biasGrad[o]+=upstream
          for channel in 0..<perGroup:
            for a in 0..<kh:
              for z in 0..<kw:
                let hi=u*c.strideH-c.paddingH+a*c.dilationH
                let wi=v*c.strideW-c.paddingW+z*c.dilationW
                if hi >= 0 and hi < h and wi >= 0 and wi < width:
                  let xi=((n*ci+group*perGroup+channel)*h+hi)*width+wi
                  let weightIndex=((o*perGroup+channel)*kh+a)*kw+z
                  result.output[yi]+=x[xi]*w[weightIndex]
                  result.inputGrad[xi]+=upstream*w[weightIndex]
                  result.weightGrad[weightIndex]+=upstream*x[xi]

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let deviceKind=if selection == "cpu": oclCpuTest else: oclGpu
let ctx=newOpenClContext(deviceKind=deviceKind,memoryLimit=16*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu == (deviceKind == oclGpu)
var cases=0

proc qualify(xs,ws: seq[int]; config: OpenClConv2dConfig; withBias=true) =
  let x=fixture(xs,1)
  let w=fixture(ws,5)
  let bias=fixture([ws[0]],2)
  let bv=if withBias: values(bias) else: newSeq[float64]()
  let forward=oracle(values(x),values(w),bv,@[],xs,ws,config)
  doAssert conv2dOutputShape(xs,ws,config) == forward.shape
  let grad=fixture(forward.shape,11)
  let expected=oracle(values(x),values(w),bv,values(grad),xs,ws,config)
  let dx=toDevice(ctx,x)
  let dw=toDevice(ctx,w)
  let db=if withBias: toDevice(ctx,bias) else: nil
  let dg=toDevice(ctx,grad)
  var y,again: OpenClTensor
  var derivatives: OpenClConv2dGrads
  try:
    y=conv2d(dx,dw,db,config)
    doAssert y.shape == expected.shape
    check(toCpu(y),expected.output)
    derivatives=conv2dBackward(dx,dw,dg,config)
    check(toCpu(derivatives.input),expected.inputGrad)
    check(toCpu(derivatives.weight),expected.weightGrad)
    check(toCpu(derivatives.bias),expected.biasGrad)
    again=conv2d(dx,dw,db,config)
    exact(toCpu(y),toCpu(again))
    exact(toCpu(dx),x)
    exact(toCpu(dw),w)
    exact(toCpu(dg),grad)
    if db != nil: exact(toCpu(db),bias)
  finally:
    close(derivatives)
    for t in [y,again,dg,db,dw,dx]: close(t)
  doAssert ctx.deviceBytes == 0
  inc cases

try:
  qualify(@[2,2,5,7],@[3,2,3,2],openClConv2dConfig(strideW=2,paddingH=1,paddingW=1))
  qualify(@[1,4,7,6],@[6,2,2,3],openClConv2dConfig(strideH=2,paddingH=1,paddingW=2,dilationH=2,groups=2))
  qualify(@[2,3,5,4],@[6,1,3,3],openClConv2dConfig(paddingH=1,paddingW=1,groups=3))
  qualify(@[1,2,4,5],@[2,2,1,1],openClConv2dConfig(),false)
  qualify(@[1,1,3,5],@[1,1,2,2],openClConv2dConfig(paddingH=3,paddingW=2))
  qualify(@[1,1,1,1],@[1,1,1,1],openClConv2dConfig())
  qualify(@[1,1,15,17],@[1,1,1,1],openClConv2dConfig())
  qualify(@[1,1,16,16],@[1,1,1,1],openClConv2dConfig())
  qualify(@[1,1,1,257],@[1,1,1,1],openClConv2dConfig())
  qualify(@[0,2,5,7],@[4,1,3,3],openClConv2dConfig(groups=2))

  block finiteDifferences:
    let xs = @[1,2,4,5]
    let ws = @[2,1,2,2]
    let c=openClConv2dConfig(strideH=2,paddingH=1,paddingW=1,dilationW=2,groups=2)
    let x=values(fixture(xs,1))
    let w=values(fixture(ws,3))
    let b=values(fixture([2],7))
    let initial=oracle(x,w,b,@[],xs,ws,c)
    let g=values(fixture(initial.shape,9))
    let reference=oracle(x,w,b,g,xs,ws,c)
    proc objective(a: Reference): float64 =
      for i,v in a.output: result+=v*g[i]
    for variable in 0..2:
      let size=if variable == 0: x.len elif variable == 1: w.len else: b.len
      for index in [0,size div 2,size-1]:
        var xx=values(fixture(xs,1))
        var ww=values(fixture(ws,3))
        var bb=values(fixture([2],7))
        let epsilon=1e-5
        if variable == 0: xx[index]+=epsilon
        elif variable == 1: ww[index]+=epsilon
        else: bb[index]+=epsilon
        let hi=objective(oracle(xx,ww,bb,@[],xs,ws,c))
        if variable == 0: xx[index]-=2*epsilon
        elif variable == 1: ww[index]-=2*epsilon
        else: bb[index]-=2*epsilon
        let lo=objective(oracle(xx,ww,bb,@[],xs,ws,c))
        let expected=if variable == 0: reference.inputGrad[index]
                     elif variable == 1: reference.weightGrad[index]
                     else: reference.biasGrad[index]
        doAssert abs((hi-lo)/(2*epsilon)-expected) < 1e-7
    # Compare the device VJP of this exact finite-difference fixture, too.
    let dx=toDevice(ctx,fixture(xs,1))
    let dw=toDevice(ctx,fixture(ws,3))
    let dg=toDevice(ctx,fixture(initial.shape,9))
    let actual=conv2dBackward(dx,dw,dg,c)
    check(toCpu(actual.input),reference.inputGrad)
    check(toCpu(actual.weight),reference.weightGrad)
    check(toCpu(actual.bias),reference.biasGrad)
    close(actual)
    for t in [dx,dw,dg]: close(t)
    inc cases

  block reluAndTraining:
    let xs = @[2,1,4,5]
    let ws = @[2,1,2,2]
    let c=openClConv2dConfig(paddingH=1,paddingW=1)
    let hx=fixture(xs,2)
    var expectedW=values(fixture(ws,4))
    var expectedB=values(fixture([2],13))
    let expectedX=values(hx)
    let outputShape=oracle(expectedX,expectedW,expectedB,@[],xs,ws,c).shape
    let target=full(outputShape,0.2'f32)
    let targetValues=values(target)
    let dx=toDevice(ctx,hx)
    let dt=toDevice(ctx,target)
    var weight=toDevice(ctx,fixture(ws,4))
    var bias=toDevice(ctx,fixture([2],13))
    try:
      for step in 0..<12:
        let predicted=oracle(expectedX,expectedW,expectedB,@[],xs,ws,c)
        var referenceLoss=0.0
        var upstream=newSeq[float64](predicted.output.len)
        for i,z in predicted.output:
          let value=max(0.0,z)
          let delta=value-targetValues[i]
          referenceLoss+=delta*delta/float64(upstream.len)
          if z > 0: upstream[i]=2*delta/float64(upstream.len)
        let refGrad=oracle(expectedX,expectedW,expectedB,upstream,xs,ws,c)
        let y=conv2d(dx,weight,bias,c,useRelu=true)
        let loss=mseLoss(y,dt)
        check(toCpu(loss),@[referenceLoss])
        let gy=mseGradient(y,dt)
        let grad=conv2dBackward(dx,weight,gy,c,activation=y)
        check(toCpu(grad.input),refGrad.inputGrad)
        check(toCpu(grad.weight),refGrad.weightGrad)
        check(toCpu(grad.bias),refGrad.biasGrad)
        let rate=if step < 5: 0.03'f32 else: 0.01'f32
        let nw=sgdCandidate(weight,grad.weight,rate)
        let nb=sgdCandidate(bias,grad.bias,rate)
        doAssert allFinite(nw) and allFinite(nb)
        close(weight)
        close(bias)
        weight=nw
        bias=nb
        for i in 0..<expectedW.len: expectedW[i]-=float64(rate)*refGrad.weightGrad[i]
        for i in 0..<expectedB.len: expectedB[i]-=float64(rate)*refGrad.biasGrad[i]
        check(toCpu(weight),expectedW)
        check(toCpu(bias),expectedB)
        close(grad)
        for t in [gy,loss,y]: close(t)
    finally:
      for t in [weight,bias,dt,dx]: close(t)
    inc cases

  block stridedInputsAndZeroDerivative:
    let source=fixture([1,1,3,6])
    let x=source.slice(3,1,5)
    let w=fixture([1,1,2,2])
    let dx=toDevice(ctx,x)
    let dw=toDevice(ctx,w)
    let dims=conv2dOutputShape(x.shape,w.shape)
    let outp=conv2d(dx,dw)
    let expected=oracle(values(x),values(w),@[],@[],x.shape,w.shape,openClConv2dConfig())
    check(toCpu(outp),expected.output)
    let g=toDevice(ctx,ones(dims))
    let zero=toDevice(ctx,zeros(dims))
    let result=conv2dBackward(dx,dw,g,activation=zero)
    for t in [result.input,result.weight,result.bias]:
      for v in values(toCpu(t)): doAssert v == 0
    close(result)
    for t in [dx,dw,outp,g,zero]: close(t)
    inc cases

  block invalidGeometry:
    rejected: discard conv2dOutputShape([1,2,4,5],[2,1,2,2])
    rejected: discard conv2dOutputShape([1,1,0,5],[1,1,1,1])
    rejected: discard conv2dOutputShape([1,1,4,5],[1,1,9,9])
    rejected: discard conv2dOutputShape([1,1,4],[1,1,1,1])
    rejected: discard conv2dOutputShape([1,1,4,5],[1,1,0,1])
    rejected: discard openClConv2dConfig(strideH=0)
    rejected: discard openClConv2dConfig(dilationW=0)
    rejected: discard openClConv2dConfig(paddingW = -1)
    rejected: discard openClConv2dConfig(groups=0)
    rejected: discard conv2dOutputShape([1,3,5,5],[4,1,1,1],openClConv2dConfig(groups=2))
    rejected: discard conv2dOutputShape([1,1,1,1],[1,1,1,1],openClConv2dConfig(paddingH=int(high(cint))))
    rejected: discard conv2dOutputShape([int(high(cint)),int(high(cint)),2,2],
                                       [1,int(high(cint)),1,1])
    let x=toDevice(ctx,ones([1,1,3,3]))
    let w=toDevice(ctx,ones([1,1,2,2]))
    let g=toDevice(ctx,ones([1,1,2,2]))
    let wrong=toDevice(ctx,ones([2]))
    let used=ctx.deviceBytes
    rejected: discard conv2d(x,w,wrong)
    rejected: discard conv2dBackward(x,w,wrong)
    rejected: discard conv2dBackward(x,w,g,activation=wrong)
    rejected: discard conv2d(OpenClTensor(nil),w)
    var invalid=openClConv2dConfig()
    invalid.groups=0
    rejected: discard conv2d(x,w,config=invalid)
    doAssert ctx.deviceBytes == used
    let other=newOpenClContext(deviceKind=deviceKind)
    let foreign=toDevice(other,ones([1,1,2,2]))
    rejected: discard conv2d(x,foreign)
    rejected: discard conv2dBackward(x,w,foreign)
    close(other)
    rejected: discard conv2d(x,foreign)
    close(foreign)
    doAssert other.deviceBytes == 0
    for t in [x,w,g,wrong]: close(t)
    inc cases

  block allocationRollback:
    let small=newOpenClContext(deviceKind=deviceKind,memoryLimit=256)
    let x=toDevice(small,ones([1,1,3,3]))
    let w=toDevice(small,ones([1,1,2,2]))
    let b=toDevice(small,ones([1]))
    let g=toDevice(small,ones([1,1,2,2]))
    let used=small.deviceBytes
    doAssert used == 72
    for room in [32,48,52]:
      let ballast=toDevice(small,zeros([(256-used-room) div 4]))
      let occupied=small.deviceBytes
      rejected: discard conv2dBackward(x,w,g)
      doAssert small.deviceBytes == occupied
      exact(toCpu(x),ones([1,1,3,3]))
      exact(toCpu(w),ones([1,1,2,2]))
      close(ballast)
    let ballast=toDevice(small,zeros([(256-used-12) div 4]))
    rejected: discard conv2d(x,w,b)
    close(ballast)
    let ok=conv2d(x,w,b)
    check(toCpu(ok),@[5.0,5.0,5.0,5.0])
    close(ok)
    close(small)
    rejected: discard conv2d(x,w,b)
    for t in [x,w,b,g]: close(t)
    doAssert small.deviceBytes == 0
    inc cases

  block preserveNonfinite:
    let host=ones([1,1,1,1])
    host.basePtr[0]=NaN.float32
    let x=toDevice(ctx,host)
    let w=toDevice(ctx,ones([1,1,1,1]))
    let y=conv2d(x,w,useRelu=true)
    doAssert not allFinite(y)
    for t in [x,w,y]: close(t)
    inc cases
  doAssert ctx.deviceBytes == 0
finally:
  close(ctx)

let report = %*{"schema":"nimml-opencl-convolution-qualification/v1","cases":cases,
  "passed":true,"device":info.name,"platform":info.platform,"version":info.version,
  "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,"selection":selection,
  "nim_version":NimVersion,"commit":getEnv("GITHUB_SHA"),
  "scope":"NCHW grouped convolution primitives and manual SGD; no Model/CNN conversion"}
let output=getEnv("NIMML_OPENCL_CONV_REPORT")
if output.len > 0: writeFile(output,$report & "\n")
echo "PASS OpenCL convolution: ",cases," scenarios, isGpu=",info.isGpu
