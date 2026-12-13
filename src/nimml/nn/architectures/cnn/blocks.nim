## Blocs résiduels CNN (pre-activation) et petite CNN vision.
import ../../../core/[alloc, tensor]
import ../../../ops/elementwise
import ../../layer
import ../../layers/[convolution, pooling, fusions, flatten, linear]
import ../../layers/sequence_common

type
  ResidualConvBlock* = ref object of Layer
    ## Deux Conv3×3 + BN+ReLU avec saut résiduel (projection 1×1 si canaux changent).
    conv1*: ConvBiasActLayer
    conv2*: ConvLayer
    bn2*: NormActLayer
    proj*: ConvLayer ## nil si identité
    cacheResidual: Tensor

  TinyVisionCnn* = ref object of Layer
    ## CNN type vision : stem → residual → pool → residual → pool → dense.
    stem*: ConvBiasActLayer
    block1*: ResidualConvBlock
    pool1*: MaxPoolLayer
    block2*: ResidualConvBlock
    pool2*: MaxPoolLayer
    flat*: FlattenLayer
    head*: DenseLayer
    inH*, inW*, nClasses*: int

proc residualConvBlock*(inC, outC: int; stride = 1; name = "";
                        kernel = ckFused): ResidualConvBlock =
  result = ResidualConvBlock(name: name, training: true)
  let p = if stride == 1: 1 else: 1
  result.conv1 = convBiasAct(inC, outC, 3, 3, stride, stride, p, p, faRelu,
                             name & "/c1", kernel)
  result.conv2 = conv2d(outC, outC, 3, 3, 1, 1, 1, 1, name & "/c2", kernel)
  result.bn2 = batchNormAct2d(outC, faRelu, name = name & "/bn2")
  if inC != outC or stride != 1:
    result.proj = conv2d(inC, outC, 1, 1, stride, stride, 0, 0, name & "/proj",
                         ckDirect)
  for ch in [Layer(result.conv1), Layer(result.conv2), Layer(result.bn2)]:
    attach(result, ch)
  if result.proj != nil:
    attach(result, result.proj)

proc syncTrain(l: ResidualConvBlock) =
  l.conv1.training = l.training
  l.conv2.training = l.training
  l.bn2.training = l.training
  l.bn2.bn.training = l.training
  if l.proj != nil: l.proj.training = l.training

method forward*(l: ResidualConvBlock, x: Tensor): Tensor =
  syncTrain(l)
  l.cacheResidual = x
  var h = forward(l.conv1, x)
  h = forward(l.conv2, h)
  h = forward(l.bn2, h)
  let skip = if l.proj != nil: forward(l.proj, x) else: x
  result = empty(h.shape)
  addInto(result, h, skip)

method backward*(l: ResidualConvBlock, gy: Tensor): Tensor =
  ## ∇skip + ∇main ; gy partagé.
  var gMain = backward(l.bn2, gy)
  gMain = backward(l.conv2, gMain)
  gMain = backward(l.conv1, gMain)
  if l.proj != nil:
    let gSkip = backward(l.proj, gy)
    result = empty(gMain.shape)
    addInto(result, gMain, gSkip)
  else:
    result = empty(gMain.shape)
    addInto(result, gMain, gy)

proc tinyVisionCnn*(inC, nClasses: int; inH = 32, inW = 32;
                    kernel = ckFused; name = "tinyVision"): TinyVisionCnn =
  ## Entrée [N,inC,inH,inW] → logits [N,nClasses].
  result = TinyVisionCnn(name: name, training: true,
                         inH: inH, inW: inW, nClasses: nClasses)
  result.stem = convBiasAct(inC, 16, 3, 3, 1, 1, 1, 1, faRelu, name & "/stem",
                            kernel)
  result.block1 = residualConvBlock(16, 32, 1, name & "/b1", kernel)
  result.pool1 = maxPool2d(2, 2, 2, 2, name & "/p1")
  result.block2 = residualConvBlock(32, 64, 1, name & "/b2", kernel)
  result.pool2 = maxPool2d(2, 2, 2, 2, name & "/p2")
  result.flat = flatten(name & "/fl")
  let h2 = inH div 4
  let w2 = inW div 4
  result.head = dense(64 * h2 * w2, nClasses, name & "/fc")
  for ch in [Layer(result.stem), Layer(result.block1), Layer(result.pool1),
             Layer(result.block2), Layer(result.pool2), Layer(result.flat),
             Layer(result.head)]:
    attach(result, ch)

proc syncTrain(l: TinyVisionCnn) =
  for ch in [Layer(l.stem), Layer(l.block1), Layer(l.pool1),
             Layer(l.block2), Layer(l.pool2), Layer(l.flat), Layer(l.head)]:
    ch.training = l.training
  l.block1.syncTrain()
  l.block2.syncTrain()

method forward*(l: TinyVisionCnn, x: Tensor): Tensor =
  doAssert x.shape.len == 4 and x.shape[2] == l.inH and x.shape[3] == l.inW
  syncTrain(l)
  result = forward(l.stem, x)
  result = forward(l.block1, result)
  result = forward(l.pool1, result)
  result = forward(l.block2, result)
  result = forward(l.pool2, result)
  result = forward(l.flat, result)
  result = forward(l.head, result)

method backward*(l: TinyVisionCnn, gy: Tensor): Tensor =
  result = backward(l.head, gy)
  result = backward(l.flat, result)
  result = backward(l.pool2, result)
  result = backward(l.block2, result)
  result = backward(l.pool1, result)
  result = backward(l.block1, result)
  result = backward(l.stem, result)
