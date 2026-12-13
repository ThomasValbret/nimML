## Convolution directe en tuiles NCHW — spécialisée par taille de noyau (`static`).
## Évite la matérialisation im2col et le détour NHWC de la référence.
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
import ./common

proc conv2dDirectFwdGeneric(
    src, filters, bias, dst: ptr UncheckedArray[Scalar];
    batch, nIn, nOut, height, width, outH, outW,
    filterH, filterW, strideH, strideW, padH, padW: int) =
  ## Boucle générique (noyaux arbitraires).
  let work = batch * nOut
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div nOut
      let oc = job mod nOut
      let b0 = if bias != nil: bias[oc] else: 0.0
      for oh in 0..<outH:
        for ow in 0..<outW:
          var acc = b0
          for ic in 0..<nIn:
            for fy in 0..<filterH:
              let ih = oh * strideH + fy - padH
              if ih < 0 or ih >= height: continue
              for fx in 0..<filterW:
                let iw = ow * strideW + fx - padW
                if iw < 0 or iw >= width: continue
                acc += src[nchwIdx(n, ic, ih, iw, nIn, height, width)] *
                       filters[weightIdx(oc, ic, fy, fx, nIn, filterH, filterW)]
          dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = acc
  )

proc conv2dDirectFwd1x1(
    src, filters, bias, dst: ptr UncheckedArray[Scalar];
    batch, nIn, nOut, height, width, strideH, strideW, padH, padW: int) =
  ## Spécialisation `static` 1×1 : produit canalaire + stride.
  let outH = (height + 2 * padH - 1) div strideH + 1
  let outW = (width + 2 * padW - 1) div strideW + 1
  let work = batch * nOut
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div nOut
      let oc = job mod nOut
      let b0 = if bias != nil: bias[oc] else: 0.0
      for oh in 0..<outH:
        let ih = oh * strideH - padH
        if ih < 0 or ih >= height: continue
        for ow in 0..<outW:
          let iw = ow * strideW - padW
          if iw < 0 or iw >= width: continue
          var acc = b0
          for ic in 0..<nIn:
            acc += src[nchwIdx(n, ic, ih, iw, nIn, height, width)] *
                   filters[weightIdx(oc, ic, 0, 0, nIn, 1, 1)]
          dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = acc
  )

proc conv2dDirectFwd3x3(
    src, filters, bias, dst: ptr UncheckedArray[Scalar];
    batch, nIn, nOut, height, width, outH, outW,
    strideH, strideW, padH, padW: int) =
  ## Spécialisation `static` 3×3 : déroulage fy/fx.
  let work = batch * nOut
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div nOut
      let oc = job mod nOut
      let b0 = if bias != nil: bias[oc] else: 0.0
      for oh in 0..<outH:
        for ow in 0..<outW:
          var acc = b0
          for ic in 0..<nIn:
            for fy in 0..2:
              let ih = oh * strideH + fy - padH
              if ih < 0 or ih >= height: continue
              for fx in 0..2:
                let iw = ow * strideW + fx - padW
                if iw < 0 or iw >= width: continue
                acc += src[nchwIdx(n, ic, ih, iw, nIn, height, width)] *
                       filters[weightIdx(oc, ic, fy, fx, nIn, 3, 3)]
          dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = acc
  )

proc conv2dDirectForward*(x, weights, bias: Tensor;
                          strideH, strideW, padH, padW: int): Tensor =
  ## Forward NCHW directe. `bias` peut être nil.
  doAssert x.shape.len == 4 and weights.shape.len == 4
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  doAssert weights.shape[1] == nIn
  let filterH = weights.shape[2]
  let filterW = weights.shape[3]
  let (outH, outW) = outSpatial(height, width, filterH, filterW,
                                strideH, strideW, padH, padW)
  doAssert outH > 0 and outW > 0
  result = zeros([batch, nOut, outH, outW])
  let src = x.contiguous.basePtr
  let filters = weights.contiguous.basePtr
  let biasPtr = if bias != nil: bias.contiguous.basePtr else: nil
  let dst = result.basePtr
  if filterH == 1 and filterW == 1:
    conv2dDirectFwd1x1(src, filters, biasPtr, dst, batch, nIn, nOut,
                       height, width, strideH, strideW, padH, padW)
  elif filterH == 3 and filterW == 3:
    conv2dDirectFwd3x3(src, filters, biasPtr, dst, batch, nIn, nOut,
                       height, width, outH, outW, strideH, strideW, padH, padW)
  else:
    conv2dDirectFwdGeneric(src, filters, biasPtr, dst, batch, nIn, nOut,
                           height, width, outH, outW, filterH, filterW,
                           strideH, strideW, padH, padW)

proc conv2dDirectBackward*(gy, x, weights: Tensor;
                           strideH, strideW, padH, padW: int;
                           gradW, gradB: Tensor): Tensor =
  ## Backward : ∇x, accumule ∇W et ∇b. Sortie NCHW.
  doAssert gy.shape.len == 4 and x.shape.len == 4 and weights.shape.len == 4
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  let filterH = weights.shape[2]
  let filterW = weights.shape[3]
  let outH = gy.shape[2]
  let outW = gy.shape[3]
  doAssert gy.shape[0] == batch and gy.shape[1] == nOut
  result = zeros([batch, nIn, height, width])
  let gOut = gy.contiguous.basePtr
  let src = x.contiguous.basePtr
  let filters = weights.contiguous.basePtr
  let gIn = result.basePtr
  let gFilters = gradW.basePtr
  let gBias = if gradB != nil: gradB.basePtr else: nil

  parallelForChunks(nOut, proc(t0, t1: int) {.gcsafe.} =
    for oc in t0..<t1:
      var db: Scalar = 0
      for n in 0..<batch:
        for oh in 0..<outH:
          for ow in 0..<outW:
            db += gOut[nchwIdx(n, oc, oh, ow, nOut, outH, outW)]
      if gBias != nil: gBias[oc] += db
      for ic in 0..<nIn:
        for fy in 0..<filterH:
          for fx in 0..<filterW:
            var s: Scalar = 0
            for n in 0..<batch:
              for oh in 0..<outH:
                for ow in 0..<outW:
                  let ih = oh * strideH + fy - padH
                  let iw = ow * strideW + fx - padW
                  if ih < 0 or iw < 0 or ih >= height or iw >= width: continue
                  s += gOut[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] *
                       src[nchwIdx(n, ic, ih, iw, nIn, height, width)]
            gFilters[weightIdx(oc, ic, fy, fx, nIn, filterH, filterW)] += s
  )

  let workX = batch * nIn
  parallelForChunks(workX, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div nIn
      let ic = job mod nIn
      for ih in 0..<height:
        for iw in 0..<width:
          var acc: Scalar = 0
          for oc in 0..<nOut:
            for fy in 0..<filterH:
              let numH = ih + padH - fy
              if numH < 0 or (numH mod strideH) != 0: continue
              let oh = numH div strideH
              if oh < 0 or oh >= outH: continue
              for fx in 0..<filterW:
                let numW = iw + padW - fx
                if numW < 0 or (numW mod strideW) != 0: continue
                let ow = numW div strideW
                if ow < 0 or ow >= outW: continue
                acc += gOut[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] *
                       filters[weightIdx(oc, ic, fy, fx, nIn, filterH, filterW)]
          gIn[nchwIdx(n, ic, ih, iw, nIn, height, width)] = acc
  )
