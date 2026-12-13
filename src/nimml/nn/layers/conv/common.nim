## Utilitaires partagés des noyaux de convolution (layout NCHW, tuiles).
## Pas de dépendance à `backend/` — utilise uniquement tenseurs + GEMM public.
import ../../../core/[alloc, tensor]

const
  ## Tuile spatiale par défaut pour im2col fusionné / directe.
  DefaultSpatialTile* = 64
  ## Seuil (éléments sortie × canaux) au-delà duquel on parallélise.
  ParallelThresh* = 4096

proc outSpatial*(heightIn, widthIn, filterH, filterW, strideH, strideW,
                 padH, padW: int): tuple[outH, outW: int] {.inline.} =
  ## Dimensions spatiales de sortie.
  ((heightIn + 2 * padH - filterH) div strideH + 1,
   (widthIn + 2 * padW - filterW) div strideW + 1)

proc nchwIdx*(batch, channel, row, col, nChannels, height, width: int): int {.inline.} =
  ((batch * nChannels + channel) * height + row) * width + col

proc weightIdx*(outChannel, inChannel, filterY, filterX,
                nInChannels, filterHeight, filterWidth: int): int {.inline.} =
  ((outChannel * nInChannels + inChannel) * filterHeight + filterY) * filterWidth + filterX

proc clampSample*(px: ptr UncheckedArray[Scalar];
                  batch, channel, row, col, nChannels, height, width: int): Scalar {.inline.} =
  ## Lecture NCHW avec zéro hors image (padding implicite).
  if row < 0 or col < 0 or row >= height or col >= width: return 0.0
  px[nchwIdx(batch, channel, row, col, nChannels, height, width)]
