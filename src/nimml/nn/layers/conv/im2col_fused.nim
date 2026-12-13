## im2col fusionné avec GEMM : tuiles spatiales sans matérialiser toute la matrice.
## Réutilise `matmul` / `matmulAccum` publics (ne touche pas au GEMM de base).
import ../../../core/[alloc, tensor]
import ../../../ops/[gemm, linalg]
import ../../../parallel/pool
import ./common

## Tampons tuile réutilisés (thread-local) pour limiter les allocs.
var tlPack {.threadvar.}: Tensor
var tlOut2d {.threadvar.}: Tensor

proc ensureTileBufs(nRows, depth, nOut: int) =
  ## Capacité exacte tile×depth / tile×nOut (évite strides incorrects).
  if tlPack == nil or tlPack.shape[0] != nRows or tlPack.shape[1] != depth:
    tlPack = zeros([nRows, depth])
  if tlOut2d == nil or tlOut2d.shape[0] != nRows or tlOut2d.shape[1] != nOut:
    tlOut2d = zeros([nRows, nOut])

proc packIm2colTile(
    src: ptr UncheckedArray[Scalar];
    batch, nChannels, height, width, filterH, filterW,
    strideH, strideW, padH, padW, outH, outW: int;
    row0, nRows: int; dst: ptr UncheckedArray[Scalar]) =
  ## Remplit `dst` [nRows, C*kH*kW] pour les lignes im2col [row0, row0+nRows).
  let depth = nChannels * filterH * filterW
  let spatial = outH * outW
  for r in 0..<nRows:
    let row = row0 + r
    let n = row div spatial
    let rem = row mod spatial
    let oh = rem div outW
    let ow = rem mod outW
    var col = 0
    for c in 0..<nChannels:
      for fy in 0..<filterH:
        let ih = oh * strideH + fy - padH
        for fx in 0..<filterW:
          let iw = ow * strideW + fx - padW
          dst[r * depth + col] =
            if ih >= 0 and ih < height and iw >= 0 and iw < width and
               n >= 0 and n < batch:
              src[nchwIdx(n, c, ih, iw, nChannels, height, width)]
            else:
              0.0
          inc col

proc weightMatOut*(weights: Tensor): Tensor =
  ## [outC, inC, kH, kW] → [inC*kH*kW, outC] (colonnes = filtres).
  let nOut = weights.shape[0]
  let nIn = weights.shape[1]
  let filterH = weights.shape[2]
  let filterW = weights.shape[3]
  result = zeros([nIn * filterH * filterW, nOut])
  let srcW = weights.contiguous.basePtr
  let dst = result.basePtr
  let ks = filterH * filterW
  for oc in 0..<nOut:
    for c in 0..<nIn:
      for fy in 0..<filterH:
        for fx in 0..<filterW:
          let rowIdx = c * ks + fy * filterW + fx
          dst[rowIdx * nOut + oc] =
            srcW[weightIdx(oc, c, fy, fx, nIn, filterH, filterW)]

proc conv2dFusedIm2colForward*(x, weights, bias: Tensor;
                               strideH, strideW, padH, padW: int;
                               tileRows = DefaultSpatialTile): Tensor =
  ## Forward : tuiles im2col → GEMM → NCHW (+ biais), sans grand buffer im2col.
  doAssert x.shape.len == 4 and weights.shape.len == 4
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  let filterH = weights.shape[2]
  let filterW = weights.shape[3]
  doAssert weights.shape[1] == nIn
  let (outH, outW) = outSpatial(height, width, filterH, filterW,
                                strideH, strideW, padH, padW)
  let rowsTotal = batch * outH * outW
  let depth = nIn * filterH * filterW
  result = zeros([batch, nOut, outH, outW])
  let src = x.contiguous.basePtr
  let wm = weightMatOut(weights)
  let biasPtr = if bias != nil: bias.contiguous.basePtr else: nil
  let dst = result.basePtr
  let tile = max(1, tileRows)
  let nTiles = (rowsTotal + tile - 1) div tile
  parallelForChunks(nTiles, proc(t0, t1: int) {.gcsafe.} =
    ensureTileBufs(tile, depth, nOut)
    let pack = tlPack
    let out2d = tlOut2d
    let packPtr = pack.basePtr
    let outPtr = out2d.basePtr
    for ti in t0..<t1:
      let rowStart = ti * tile
      let nRows = min(tile, rowsTotal - rowStart)
      packIm2colTile(src, batch, nIn, height, width, filterH, filterW,
                     strideH, strideW, padH, padW, outH, outW,
                     rowStart, nRows, packPtr)
      if nRows == tile:
        matmul(out2d, pack, wm)
      else:
        let wmPtr = wm.basePtr
        for i in 0..<nRows:
          for j in 0..<nOut:
            var s: Scalar = 0
            for k in 0..<depth:
              s += packPtr[i * depth + k] * wmPtr[k * nOut + j]
            outPtr[i * nOut + j] = s
      for i in 0..<nRows:
        let row = rowStart + i
        let n = row div (outH * outW)
        let rem = row mod (outH * outW)
        let oh = rem div outW
        let ow = rem mod outW
        for oc in 0..<nOut:
          var v = outPtr[i * nOut + oc]
          if biasPtr != nil: v += biasPtr[oc]
          dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = v
  )

proc scatterCol2imTile(
    cols: ptr UncheckedArray[Scalar];
    batch, nChannels, height, width, filterH, filterW,
    strideH, strideW, padH, padW, outH, outW: int;
    row0, nRows: int; gIn: ptr UncheckedArray[Scalar]) =
  ## Accumule un bloc de gcols dans ∇x (col2im partiel).
  let depth = nChannels * filterH * filterW
  let spatial = outH * outW
  for r in 0..<nRows:
    let row = row0 + r
    let n = row div spatial
    let rem = row mod spatial
    let oh = rem div outW
    let ow = rem mod outW
    var col = 0
    for c in 0..<nChannels:
      for fy in 0..<filterH:
        let ih = oh * strideH + fy - padH
        for fx in 0..<filterW:
          let iw = ow * strideW + fx - padW
          if ih >= 0 and ih < height and iw >= 0 and iw < width and
             n >= 0 and n < batch:
            gIn[nchwIdx(n, c, ih, iw, nChannels, height, width)] +=
              cols[r * depth + col]
          inc col

proc conv2dFusedIm2colBackward*(gy, x, weights: Tensor;
                                strideH, strideW, padH, padW: int;
                                gradW, gradB: Tensor;
                                tileRows = DefaultSpatialTile): Tensor =
  ## Backward tuilé : ∇W via (im2col)^T · gY, ∇x via col2im tuilé.
  doAssert gy.shape.len == 4 and x.shape.len == 4
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  let filterH = weights.shape[2]
  let filterW = weights.shape[3]
  let outH = gy.shape[2]
  let outW = gy.shape[3]
  let rowsTotal = batch * outH * outW
  let depth = nIn * filterH * filterW
  result = zeros([batch, nIn, height, width])
  let src = x.contiguous.basePtr
  let gOut = gy.contiguous.basePtr
  let gIn = result.basePtr
  let gFilters = gradW.basePtr
  let gBias = if gradB != nil: gradB.basePtr else: nil
  let wm = weightMatOut(weights)
  let tile = max(1, tileRows)

  if gBias != nil:
    for n in 0..<batch:
      for oc in 0..<nOut:
        var s: Scalar = 0
        for oh in 0..<outH:
          for ow in 0..<outW:
            s += gOut[nchwIdx(n, oc, oh, ow, nOut, outH, outW)]
        gBias[oc] += s

  var pack = zeros([tile, depth])
  var g2d = zeros([tile, nOut])
  var gcols = zeros([tile, depth])
  var packT = zeros([depth, tile])
  var gWtile = zeros([depth, nOut])
  let packPtr = pack.basePtr
  let g2dPtr = g2d.basePtr
  let gcolsPtr = gcols.basePtr
  var gWmat = zeros([depth, nOut])

  var rowStart = 0
  while rowStart < rowsTotal:
    let nRows = min(tile, rowsTotal - rowStart)
    packIm2colTile(src, batch, nIn, height, width, filterH, filterW,
                   strideH, strideW, padH, padW, outH, outW,
                   rowStart, nRows, packPtr)
    for i in 0..<nRows:
      let row = rowStart + i
      let n = row div (outH * outW)
      let rem = row mod (outH * outW)
      let oh = rem div outW
      let ow = rem mod outW
      for oc in 0..<nOut:
        g2dPtr[i * nOut + oc] = gOut[nchwIdx(n, oc, oh, ow, nOut, outH, outW)]
    if nRows == tile:
      # gWmat += pack^T * g2d  via GEMM
      transpose2D(packT, pack)
      matmul(gWtile, packT, g2d)
      # gcols = g2d * wm^T
      matmulBA(gcols, g2d, wm)
      for i in 0..<gWmat.numel:
        gWmat.basePtr[i] += gWtile.basePtr[i]
    else:
      # Queue courte : boucles bornées (évite shapes GEMM variables).
      let wmPtr = wm.basePtr
      let gWmatPtr = gWmat.basePtr
      for k in 0..<depth:
        for oc in 0..<nOut:
          var s: Scalar = 0
          for i in 0..<nRows:
            s += packPtr[i * depth + k] * g2dPtr[i * nOut + oc]
          gWmatPtr[k * nOut + oc] += s
      for i in 0..<nRows:
        for k in 0..<depth:
          var s: Scalar = 0
          for oc in 0..<nOut:
            s += g2dPtr[i * nOut + oc] * wmPtr[k * nOut + oc]
          gcolsPtr[i * depth + k] = s
    scatterCol2imTile(gcolsPtr, batch, nIn, height, width, filterH, filterW,
                      strideH, strideW, padH, padW, outH, outW,
                      rowStart, nRows, gIn)
    rowStart += nRows

  let ks = filterH * filterW
  let gWmatPtr = gWmat.basePtr
  for oc in 0..<nOut:
    for c in 0..<nIn:
      for fy in 0..<filterH:
        for fx in 0..<filterW:
          let rowIdx = c * ks + fy * filterW + fx
          gFilters[weightIdx(oc, c, fy, fx, nIn, filterH, filterW)] +=
            gWmatPtr[rowIdx * nOut + oc]
