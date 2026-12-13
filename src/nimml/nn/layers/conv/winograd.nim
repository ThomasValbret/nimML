## Winograd F(2,3) et F(4,3) pour convolutions 3×3, stride 1, NCHW.
## Transformées en place sur tuiles ; parité vs référence dans les tests.
import ../../../core/[alloc, tensor]
import ../../../parallel/pool
import ./common

# ---------- F(2,3) : tuile sortie 2×2, entrée 4×4 ----------

proc winogradFilterF23(g: array[9, Scalar]; u: var array[16, Scalar]) {.inline.} =
  ## G * g * G^T pour un canal filtre 3×3 → 4×4.
  let g0 = g[0]; let g1 = g[1]; let g2 = g[2]
  let g3 = g[3]; let g4 = g[4]; let g5 = g[5]
  let g6 = g[6]; let g7 = g[7]; let g8 = g[8]
  let r00 = g0; let r01 = g1; let r02 = g2
  let r10 = 0.5'f32*(g0+g3+g6); let r11 = 0.5'f32*(g1+g4+g7); let r12 = 0.5'f32*(g2+g5+g8)
  let r20 = 0.5'f32*(g0-g3+g6); let r21 = 0.5'f32*(g1-g4+g7); let r22 = 0.5'f32*(g2-g5+g8)
  let r30 = g6; let r31 = g7; let r32 = g8
  u[0] = r00; u[1] = 0.5'f32*(r00+r01+r02); u[2] = 0.5'f32*(r00-r01+r02); u[3] = r02
  u[4] = r10; u[5] = 0.5'f32*(r10+r11+r12); u[6] = 0.5'f32*(r10-r11+r12); u[7] = r12
  u[8] = r20; u[9] = 0.5'f32*(r20+r21+r22); u[10] = 0.5'f32*(r20-r21+r22); u[11] = r22
  u[12] = r30; u[13] = 0.5'f32*(r30+r31+r32); u[14] = 0.5'f32*(r30-r31+r32); u[15] = r32

proc winogradInputF23(d: array[16, Scalar]; v: var array[16, Scalar]) {.inline.} =
  ## B^T * d * B pour tuile 4×4.
  ## B^T = [[1,0,-1,0],[0,1,1,0],[0,-1,1,0],[0,1,0,-1]]
  var t: array[16, Scalar]
  for j in 0..3:
    let x0 = d[0*4+j]; let x1 = d[1*4+j]; let x2 = d[2*4+j]; let x3 = d[3*4+j]
    t[0*4+j] = x0 - x2
    t[1*4+j] = x1 + x2
    t[2*4+j] = -x1 + x2
    t[3*4+j] = x1 - x3
  for i in 0..3:
    let x0 = t[i*4+0]; let x1 = t[i*4+1]; let x2 = t[i*4+2]; let x3 = t[i*4+3]
    v[i*4+0] = x0 - x2
    v[i*4+1] = x1 + x2
    v[i*4+2] = -x1 + x2
    v[i*4+3] = x1 - x3

proc winogradOutputF23(m: array[16, Scalar]; y: var array[4, Scalar]) {.inline.} =
  ## A^T * m * A → 2×2.
  ## A^T = [[1,1,1,0],[0,1,-1,-1]]
  var t: array[8, Scalar]
  for j in 0..3:
    let x0 = m[0*4+j]; let x1 = m[1*4+j]; let x2 = m[2*4+j]; let x3 = m[3*4+j]
    t[0*4+j] = x0 + x1 + x2
    t[1*4+j] = x1 - x2 - x3
  for i in 0..1:
    let x0 = t[i*4+0]; let x1 = t[i*4+1]; let x2 = t[i*4+2]; let x3 = t[i*4+3]
    y[i*2+0] = x0 + x1 + x2
    y[i*2+1] = x1 - x2 - x3

proc loadTile4(src: ptr UncheckedArray[Scalar];
               batch, channel, row0, col0, nChannels, height, width: int;
               d: var array[16, Scalar]) {.inline.} =
  for i in 0..3:
    for j in 0..3:
      d[i*4+j] = clampSample(src, batch, channel, row0+i, col0+j,
                             nChannels, height, width)

proc conv2dWinogradF23Forward*(x, weights, bias: Tensor; padH, padW: int): Tensor =
  ## F(2,3) stride 1, noyau 3×3 uniquement.
  doAssert x.shape.len == 4 and weights.shape.len == 4
  doAssert weights.shape[2] == 3 and weights.shape[3] == 3
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  doAssert weights.shape[1] == nIn
  let (outH, outW) = outSpatial(height, width, 3, 3, 1, 1, padH, padW)
  result = zeros([batch, nOut, outH, outW])
  let src = x.contiguous.basePtr
  let filt = weights.contiguous.basePtr
  let biasPtr = if bias != nil: bias.contiguous.basePtr else: nil
  let dst = result.basePtr

  var U = newSeq[Scalar](nOut * nIn * 16)
  for oc in 0..<nOut:
    for ic in 0..<nIn:
      var g: array[9, Scalar]
      for fy in 0..2:
        for fx in 0..2:
          g[fy*3+fx] = filt[weightIdx(oc, ic, fy, fx, nIn, 3, 3)]
      var u: array[16, Scalar]
      winogradFilterF23(g, u)
      let base = (oc * nIn + ic) * 16
      for t in 0..<16: U[base + t] = u[t]

  let tilesH = (outH + 1) div 2
  let tilesW = (outW + 1) div 2
  let work = batch * nOut
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    var d, v, m: array[16, Scalar]
    var y2: array[4, Scalar]
    for job in t0..<t1:
      let n = job div nOut
      let oc = job mod nOut
      let b0 = if biasPtr != nil: biasPtr[oc] else: 0.0
      for th in 0..<tilesH:
        for tw in 0..<tilesW:
          let oh0 = th * 2
          let ow0 = tw * 2
          let ih0 = oh0 - padH
          let iw0 = ow0 - padW
          for t in 0..<16: m[t] = 0.0
          for ic in 0..<nIn:
            loadTile4(src, n, ic, ih0, iw0, nIn, height, width, d)
            winogradInputF23(d, v)
            let ub = (oc * nIn + ic) * 16
            for t in 0..<16:
              m[t] += v[t] * U[ub + t]
          winogradOutputF23(m, y2)
          for i in 0..1:
            for j in 0..1:
              let oh = oh0 + i
              let ow = ow0 + j
              if oh < outH and ow < outW:
                dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = y2[i*2+j] + b0
  )

# ---------- F(4,3) : tuile sortie 4×4, entrée 6×6 ----------

proc winogradFilterF43(g: array[9, Scalar]; u: var array[36, Scalar]) =
  ## Transformée filtre F(4,3) (G · g · Gᵀ, constantes classiques).
  let g0=g[0]; let g1=g[1]; let g2=g[2]
  let g3=g[3]; let g4=g[4]; let g5=g[5]
  let g6=g[6]; let g7=g[7]; let g8=g[8]
  let c14 = Scalar(0.25)
  let c16 = Scalar(1.0/6.0)
  let c112 = Scalar(1.0/12.0)
  let c124 = Scalar(1.0/24.0)
  var Gg: array[18, Scalar]
  Gg[0]=c14*g0; Gg[1]=c14*g1; Gg[2]=c14*g2
  Gg[3]= -c16*(g0+g3+g6); Gg[4]= -c16*(g1+g4+g7); Gg[5]= -c16*(g2+g5+g8)
  Gg[6]= -c16*(g0-g3+g6); Gg[7]= -c16*(g1-g4+g7); Gg[8]= -c16*(g2-g5+g8)
  Gg[9]= c124*g0 + c112*g3 + c16*g6
  Gg[10]=c124*g1 + c112*g4 + c16*g7
  Gg[11]=c124*g2 + c112*g5 + c16*g8
  Gg[12]=c124*g0 - c112*g3 + c16*g6
  Gg[13]=c124*g1 - c112*g4 + c16*g7
  Gg[14]=c124*g2 - c112*g5 + c16*g8
  Gg[15]=g6; Gg[16]=g7; Gg[17]=g8
  for i in 0..5:
    let r0 = Gg[i*3+0]; let r1 = Gg[i*3+1]; let r2 = Gg[i*3+2]
    u[i*6+0] = c14*r0
    u[i*6+1] = -c16*(r0+r1+r2)
    u[i*6+2] = -c16*(r0-r1+r2)
    u[i*6+3] = c124*r0 + c112*r1 + c16*r2
    u[i*6+4] = c124*r0 - c112*r1 + c16*r2
    u[i*6+5] = r2

proc winogradInputF43(d: array[36, Scalar]; v: var array[36, Scalar]) =
  ## B^T d B pour F(4,3).
  var t: array[36, Scalar]
  for j in 0..5:
    let x0=d[0*6+j]; let x1=d[1*6+j]; let x2=d[2*6+j]
    let x3=d[3*6+j]; let x4=d[4*6+j]; let x5=d[5*6+j]
    t[0*6+j] = 4'f32*x0 - 5'f32*x2 + x4
    t[1*6+j] = -4'f32*x1 - 4'f32*x2 + x3 + x4
    t[2*6+j] = 4'f32*x1 - 4'f32*x2 - x3 + x4
    t[3*6+j] = -2'f32*x1 - x2 + 2'f32*x3 + x4
    t[4*6+j] = 2'f32*x1 - x2 - 2'f32*x3 + x4
    t[5*6+j] = 4'f32*x1 - 5'f32*x3 + x5
  for i in 0..5:
    let x0=t[i*6+0]; let x1=t[i*6+1]; let x2=t[i*6+2]
    let x3=t[i*6+3]; let x4=t[i*6+4]; let x5=t[i*6+5]
    v[i*6+0] = 4'f32*x0 - 5'f32*x2 + x4
    v[i*6+1] = -4'f32*x1 - 4'f32*x2 + x3 + x4
    v[i*6+2] = 4'f32*x1 - 4'f32*x2 - x3 + x4
    v[i*6+3] = -2'f32*x1 - x2 + 2'f32*x3 + x4
    v[i*6+4] = 2'f32*x1 - x2 - 2'f32*x3 + x4
    v[i*6+5] = 4'f32*x1 - 5'f32*x3 + x5

proc winogradOutputF43(m: array[36, Scalar]; y: var array[16, Scalar]) =
  ## A^T m A → 4×4.
  var t: array[24, Scalar]
  for j in 0..5:
    let x0=m[0*6+j]; let x1=m[1*6+j]; let x2=m[2*6+j]
    let x3=m[3*6+j]; let x4=m[4*6+j]; let x5=m[5*6+j]
    t[0*6+j] = x0 + x1 + x2 + x3 + x4
    t[1*6+j] = x1 - x2 + 2'f32*x3 - 2'f32*x4
    t[2*6+j] = x1 + x2 + 4'f32*x3 + 4'f32*x4
    t[3*6+j] = x1 - x2 + 8'f32*x3 - 8'f32*x4 + x5
  for i in 0..3:
    let x0=t[i*6+0]; let x1=t[i*6+1]; let x2=t[i*6+2]
    let x3=t[i*6+3]; let x4=t[i*6+4]; let x5=t[i*6+5]
    y[i*4+0] = x0 + x1 + x2 + x3 + x4
    y[i*4+1] = x1 - x2 + 2'f32*x3 - 2'f32*x4
    y[i*4+2] = x1 + x2 + 4'f32*x3 + 4'f32*x4
    y[i*4+3] = x1 - x2 + 8'f32*x3 - 8'f32*x4 + x5

proc loadTile6(src: ptr UncheckedArray[Scalar];
               batch, channel, row0, col0, nChannels, height, width: int;
               d: var array[36, Scalar]) {.inline.} =
  for i in 0..5:
    for j in 0..5:
      d[i*6+j] = clampSample(src, batch, channel, row0+i, col0+j,
                             nChannels, height, width)

proc conv2dWinogradF43Forward*(x, weights, bias: Tensor; padH, padW: int): Tensor =
  ## F(4,3) stride 1, noyau 3×3.
  doAssert x.shape.len == 4 and weights.shape.len == 4
  doAssert weights.shape[2] == 3 and weights.shape[3] == 3
  let batch = x.shape[0]
  let nIn = x.shape[1]
  let height = x.shape[2]
  let width = x.shape[3]
  let nOut = weights.shape[0]
  doAssert weights.shape[1] == nIn
  let (outH, outW) = outSpatial(height, width, 3, 3, 1, 1, padH, padW)
  result = zeros([batch, nOut, outH, outW])
  let src = x.contiguous.basePtr
  let filt = weights.contiguous.basePtr
  let biasPtr = if bias != nil: bias.contiguous.basePtr else: nil
  let dst = result.basePtr
  var U = newSeq[Scalar](nOut * nIn * 36)
  for oc in 0..<nOut:
    for ic in 0..<nIn:
      var g: array[9, Scalar]
      for fy in 0..2:
        for fx in 0..2:
          g[fy*3+fx] = filt[weightIdx(oc, ic, fy, fx, nIn, 3, 3)]
      var u: array[36, Scalar]
      winogradFilterF43(g, u)
      let base = (oc * nIn + ic) * 36
      for t in 0..<36: U[base + t] = u[t]
  let tilesH = (outH + 3) div 4
  let tilesW = (outW + 3) div 4
  let work = batch * nOut
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    var d, v, m: array[36, Scalar]
    var y4: array[16, Scalar]
    for job in t0..<t1:
      let n = job div nOut
      let oc = job mod nOut
      let b0 = if biasPtr != nil: biasPtr[oc] else: 0.0
      for th in 0..<tilesH:
        for tw in 0..<tilesW:
          let oh0 = th * 4
          let ow0 = tw * 4
          let ih0 = oh0 - padH
          let iw0 = ow0 - padW
          for t in 0..<36: m[t] = 0.0
          for ic in 0..<nIn:
            loadTile6(src, n, ic, ih0, iw0, nIn, height, width, d)
            winogradInputF43(d, v)
            let ub = (oc * nIn + ic) * 36
            for t in 0..<36:
              m[t] += v[t] * U[ub + t]
          winogradOutputF43(m, y4)
          for i in 0..3:
            for j in 0..3:
              let oh = oh0 + i
              let ow = ow0 + j
              if oh < outH and ow < outW:
                dst[nchwIdx(n, oc, oh, ow, nOut, outH, outW)] = y4[i*4+j] + b0
  )
