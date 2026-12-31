## Independent scalar FP64 interpreter/adjoint. No NimML numerical operators,
## no OpenCL calls, and no reuse of device geometry/packing routines.
import std/math
import nimml/core/tensor
import nimml/nn/[model,layer]
import nimml/nn/layers/[convolution,linear,activation,flatten,pooling]
from nimml/gpu import OpenClOptimizerConfig, OpenClLossKind, oclMse, oclSgd, oclAdam

type
  Host64* = object
    shape*: seq[int]
    data*: seq[float64]
  NodeKind = enum rConv,rRelu,rFlatten,rDense,rMaxPool,rAvgPool
  Node = object
    kind: NodeKind
    parameter: int
    sh,sw,ph,pw,kh,kw: int
  CnnOracle* = object
    nodes: seq[Node]
    weights*,biases*,mw*,vw*,mb*,vb*: seq[Host64]
    steps*: int
  OracleGrads* = object
    loss*: float64
    weights*,biases*: seq[Host64]

proc hostZeros(shape: openArray[int]): Host64 =
  result.shape = @shape
  var count = 1
  for d in shape: count *= d
  result.data = newSeq[float64](count)

proc host64*(t: Tensor): Host64 =
  let c = t.contiguous
  result = hostZeros(t.shape)
  for i in 0..<t.numel: result.data[i] = float64(c.basePtr[i])

proc poolForward64*(x: Host64; kh,kw,sh,sw: int; maximum: bool): Host64 =
  let (n,c,h,w) = (x.shape[0],x.shape[1],x.shape[2],x.shape[3])
  let oh = (h-kh) div sh+1
  let ow = (w-kw) div sw+1
  result = hostZeros([n,c,oh,ow])
  for nc in 0..<n*c:
    for y in 0..<oh:
      for z in 0..<ow:
        var value = if maximum: x.data[nc*h*w+y*sh*w+z*sw] else: 0.0
        for ky in 0..<kh:
          for kx in 0..<kw:
            let v = x.data[nc*h*w+(y*sh+ky)*w+z*sw+kx]
            if maximum:
              if v > value: value = v
            else: value += v
        result.data[(nc*oh+y)*ow+z] = if maximum: value else: value/float64(kh*kw)

proc poolBackward64*(x,g: Host64; kh,kw,sh,sw: int; maximum: bool): Host64 =
  ## Scatter oracle, independent of the device's per-input gather algorithm.
  let (n,c,h,w) = (x.shape[0],x.shape[1],x.shape[2],x.shape[3])
  let (oh,ow) = (g.shape[2],g.shape[3])
  result = hostZeros(x.shape)
  for nc in 0..<n*c:
    for y in 0..<oh:
      for z in 0..<ow:
        let gradient = g.data[(nc*oh+y)*ow+z]
        if maximum:
          var best = nc*h*w+y*sh*w+z*sw
          for ky in 0..<kh:
            for kx in 0..<kw:
              let at = nc*h*w+(y*sh+ky)*w+z*sw+kx
              if x.data[at] > x.data[best]: best = at
          result.data[best] += gradient
        else:
          for ky in 0..<kh:
            for kx in 0..<kw:
              result.data[nc*h*w+(y*sh+ky)*w+z*sw+kx] += gradient/float64(kh*kw)

proc initOracle*(m: Model): CnnOracle =
  for l in m.layers:
    if l of ConvLayer:
      let c = ConvLayer(l)
      result.nodes.add(Node(kind:rConv,parameter:result.weights.len,
                            sh:c.sH,sw:c.sW,ph:c.pH,pw:c.pW))
      result.weights.add(host64(c.W))
      result.biases.add(host64(c.b))
    elif l of DenseLayer:
      let d = DenseLayer(l)
      result.nodes.add(Node(kind:rDense,parameter:result.weights.len))
      result.weights.add(host64(d.W))
      result.biases.add(host64(d.b))
    elif l of FlattenLayer:
      result.nodes.add(Node(kind:rFlatten))
    elif l of MaxPoolLayer:
      let p = MaxPoolLayer(l)
      result.nodes.add(Node(kind:rMaxPool,kh:p.kH,kw:p.kW,sh:p.sH,sw:p.sW))
    elif l of AvgPoolLayer:
      let p = AvgPoolLayer(l)
      result.nodes.add(Node(kind:rAvgPool,kh:p.kH,kw:p.kW,sh:p.sH,sw:p.sW))
    else:
      doAssert l of ActivationLayer and ActivationLayer(l).canonicalActivationName == "relu"
      result.nodes.add(Node(kind:rRelu))
  for w in result.weights:
    result.mw.add(hostZeros(w.shape))
    result.vw.add(hostZeros(w.shape))
  for b in result.biases:
    result.mb.add(hostZeros(b.shape))
    result.vb.add(hostZeros(b.shape))

proc forward64*(net: CnnOracle; x: Host64): seq[Host64] =
  result.add(x)
  for node in net.nodes:
    let input = result[^1]
    var output: Host64
    case node.kind
    of rFlatten:
      output = input
      output.shape = @[input.shape[0],input.data.len div input.shape[0]]
    of rRelu:
      output = hostZeros(input.shape)
      for i,v in input.data: output.data[i] = max(v,0.0)
    of rMaxPool,rAvgPool:
      output = poolForward64(input,node.kh,node.kw,node.sh,node.sw,node.kind == rMaxPool)
    of rDense:
      let weight = net.weights[node.parameter]
      let bias = net.biases[node.parameter]
      let ni = weight.shape[0]
      let no = weight.shape[1]
      output = hostZeros([input.shape[0],no])
      for row in 0..<input.shape[0]:
        for col in 0..<no:
          var value = bias.data[col]
          for k in 0..<ni: value += input.data[row*ni+k]*weight.data[k*no+col]
          output.data[row*no+col] = value
    of rConv:
      let weight = net.weights[node.parameter]
      let bias = net.biases[node.parameter]
      let (n,ci,h,w) = (input.shape[0],input.shape[1],input.shape[2],input.shape[3])
      let (co,kh,kw) = (weight.shape[0],weight.shape[2],weight.shape[3])
      let oh = (h+2*node.ph-kh) div node.sh+1
      let ow = (w+2*node.pw-kw) div node.sw+1
      output = hostZeros([n,co,oh,ow])
      for batch in 0..<n:
        for oc in 0..<co:
          for y in 0..<oh:
            for z in 0..<ow:
              var value = bias.data[oc]
              for ic in 0..<ci:
                for ky in 0..<kh:
                  for kx in 0..<kw:
                    let iy = y*node.sh+ky-node.ph
                    let ix = z*node.sw+kx-node.pw
                    if iy >= 0 and iy < h and ix >= 0 and ix < w:
                      value += input.data[((batch*ci+ic)*h+iy)*w+ix] *
                        weight.data[((oc*ci+ic)*kh+ky)*kw+kx]
              output.data[((batch*co+oc)*oh+y)*ow+z] = value
    result.add(output)

proc objective(prediction,target: Host64; kind: OpenClLossKind): tuple[loss:float64,grad:Host64] =
  result.grad = hostZeros(prediction.shape)
  if kind == oclMse:
    for i,value in prediction.data:
      let delta = value-target.data[i]
      result.loss += delta*delta/float64(prediction.data.len)
      result.grad.data[i] = 2*delta/float64(prediction.data.len)
  else:
    let n = prediction.shape[0]
    let c = prediction.shape[1]
    for row in 0..<n:
      var largest = prediction.data[row*c]
      for col in 0..<c: largest = max(largest,prediction.data[row*c+col])
      var total = 0.0
      for col in 0..<c: total += exp(prediction.data[row*c+col]-largest)
      let label = int(target.data[row])
      result.loss += (ln(total)+largest-prediction.data[row*c+label])/float64(n)
      for col in 0..<c:
        result.grad.data[row*c+col] = (exp(prediction.data[row*c+col]-largest)/total -
          (if col == label: 1.0 else: 0.0))/float64(n)

proc loss64*(net: CnnOracle; x,y: Host64; kind: OpenClLossKind): float64 =
  objective(forward64(net,x)[^1],y,kind).loss

proc gradients64*(net: CnnOracle; x,y: Host64; kind: OpenClLossKind): OracleGrads =
  let tape = forward64(net,x)
  let target = objective(tape[^1],y,kind)
  result.loss = target.loss
  var gradient = target.grad
  for w in net.weights: result.weights.add(hostZeros(w.shape))
  for b in net.biases: result.biases.add(hostZeros(b.shape))
  for index in countdown(net.nodes.high,0):
    let node = net.nodes[index]
    let input = tape[index]
    let output = tape[index+1]
    var previous = hostZeros(input.shape)
    case node.kind
    of rFlatten:
      previous.data = gradient.data
    of rRelu:
      for i,value in input.data:
        previous.data[i] = if value > 0: gradient.data[i] else: 0.0
    of rMaxPool,rAvgPool:
      previous = poolBackward64(input,gradient,node.kh,node.kw,node.sh,node.sw,node.kind == rMaxPool)
    of rDense:
      let p = node.parameter
      let weight = net.weights[p]
      let (ni,no) = (weight.shape[0],weight.shape[1])
      for row in 0..<input.shape[0]:
        for col in 0..<no:
          let g = gradient.data[row*no+col]
          result.biases[p].data[col] += g
          for k in 0..<ni:
            result.weights[p].data[k*no+col] += input.data[row*ni+k]*g
            previous.data[row*ni+k] += weight.data[k*no+col]*g
    of rConv:
      let p = node.parameter
      let weight = net.weights[p]
      let (n,ci,h,w) = (input.shape[0],input.shape[1],input.shape[2],input.shape[3])
      let (co,kh,kw) = (weight.shape[0],weight.shape[2],weight.shape[3])
      let (oh,ow) = (output.shape[2],output.shape[3])
      for batch in 0..<n:
        for oc in 0..<co:
          for oy in 0..<oh:
            for ox in 0..<ow:
              let g = gradient.data[((batch*co+oc)*oh+oy)*ow+ox]
              result.biases[p].data[oc] += g
              for ic in 0..<ci:
                for ky in 0..<kh:
                  for kx in 0..<kw:
                    let iy = oy*node.sh+ky-node.ph
                    let ix = ox*node.sw+kx-node.pw
                    if iy >= 0 and iy < h and ix >= 0 and ix < w:
                      let at = ((batch*ci+ic)*h+iy)*w+ix
                      let wi = ((oc*ci+ic)*kh+ky)*kw+kx
                      previous.data[at] += weight.data[wi]*g
                      result.weights[p].data[wi] += input.data[at]*g
    gradient = previous

proc update64(value: var Host64; first,second: var Host64; gradient: Host64;
              opt: OpenClOptimizerConfig; step: int; rate: float64) =
  for i in 0..<value.data.len:
    if opt.kind == oclSgd:
      value.data[i] -= rate*gradient.data[i]
    else:
      let b1 = float64(opt.beta1)
      let b2 = float64(opt.beta2)
      let decay = float64(opt.weightDecay)
      let g = gradient.data[i] + (if opt.kind == oclAdam: decay*value.data[i] else: 0.0)
      first.data[i] = b1*first.data[i]+(1-b1)*g
      second.data[i] = b2*second.data[i]+(1-b2)*g*g
      let corrected = first.data[i]/(1-pow(b1,float64(step)))
      let variance = second.data[i]/(1-pow(b2,float64(step)))
      let old = if opt.kind == oclAdam: value.data[i] else: value.data[i]*(1-rate*decay)
      value.data[i] = old-rate*corrected/(sqrt(variance)+float64(opt.epsilon))

proc step64*(net: var CnnOracle; x,y: Host64; kind: OpenClLossKind;
             opt: OpenClOptimizerConfig; rate: float32): float64 =
  let g = gradients64(net,x,y,kind)
  inc net.steps
  for i in 0..<net.weights.len:
    update64(net.weights[i],net.mw[i],net.vw[i],g.weights[i],opt,net.steps,float64(rate))
    update64(net.biases[i],net.mb[i],net.vb[i],g.biases[i],opt,net.steps,float64(rate))
  g.loss
