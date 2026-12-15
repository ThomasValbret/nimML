## RoPE (rotary position embeddings) + extensions NTK / linéaire / YaRN.
## Extrait de l'attention pour une API réutilisable (audit LM).
import std/math
import ../../core/[alloc, tensor]
import ./sequence_common

type
  RopeScalingKind* = enum
    rsNone   ## RoPE classique (base θ seule).
    rsLinear ## Interpolation de positions : pos' = pos / scale.
    rsNtk    ## Base NTK-aware : base' = base · scale^(d/(d−2)).
    rsYarn   ## YaRN : mélange extrapolation / interpolation par bande.

  RopeLayout* = enum
    rlAdjacent   ## Paires (0,1), (2,3), … (GPT-J / défaut historique nimML).
    rlRotateHalf ## Première/seconde moitié (Llama / GPT-NeoX HF).

  RopeConfig* = object
    base*: float64              ## Base θ ; 0 = RoPE désactivé.
    scaling*: RopeScalingKind
    scale*: float64             ## Facteur d'extension L_new/L_train (≥ 1).
    originalLen*: int           ## Longueur d'entraînement (YaRN) ; 0 → dérivé.
    yarnBetaFast*: float64      ## Rotations « rapides » (défaut 32).
    yarnBetaSlow*: float64      ## Rotations « lentes » (défaut 1).
    layout*: RopeLayout         ## Appariement des dimensions dans la tête.

proc ropeDisabled*(): RopeConfig =
  RopeConfig(base: 0.0, scaling: rsNone, scale: 1.0, originalLen: 0,
             yarnBetaFast: 32.0, yarnBetaSlow: 1.0, layout: rlAdjacent)

proc ropeConfig*(base: float64; scaling = rsNone; scale = 1.0;
                 originalLen = 0; yarnBetaFast = 32.0;
                 yarnBetaSlow = 1.0; layout = rlAdjacent): RopeConfig =
  ## Construit une config RoPE validée (base 0 = désactivé).
  if base == 0.0:
    trCheck(scaling == rsNone and scale == 1.0, "RoPE désactivé sans scaling")
    return ropeDisabled()
  trCheck(base > 1.0 and base < Inf, "base RoPE invalide")
  trCheck(scale > 0.0 and scale < Inf, "scale RoPE invalide")
  trCheck(originalLen >= 0, "originalLen RoPE")
  trCheck(yarnBetaFast > 0.0 and yarnBetaSlow > 0.0, "YaRN betas")
  if scaling in {rsLinear, rsNtk, rsYarn}:
    trCheck(scale >= 1.0, "scale d'extension RoPE doit être ≥ 1")
  if scaling == rsYarn and originalLen == 0:
    ## Longueur d'entraînement implicite si non fournie : 2048 (convention courante).
    discard
  result = RopeConfig(base: base, scaling: scaling, scale: scale,
                      originalLen: originalLen, yarnBetaFast: yarnBetaFast,
                      yarnBetaSlow: yarnBetaSlow, layout: layout)

proc validateRopeHeadDim*(cfg: RopeConfig; dh: int) =
  if cfg.base == 0.0: return
  trCheck(dh > 0 and dh mod 2 == 0, "RoPE exige une dimension de tête paire")
  if cfg.scaling == rsNtk:
    trCheck(dh > 2, "NTK exige dh > 2")

proc ntkBase*(cfg: RopeConfig; dh: int): float64 =
  ## Base effective NTK-aware.
  if cfg.scale <= 1.0: return cfg.base
  cfg.base * pow(cfg.scale, float64(dh) / float64(dh - 2))

proc yarnAttnFactor*(cfg: RopeConfig): float64 =
  ## Facteur multiplicatif YaRN sur les scores (ou Q) : 0,1·ln(scale)+1.
  if cfg.scaling != rsYarn or cfg.scale <= 1.0: return 1.0
  0.1 * ln(cfg.scale) + 1.0

proc yarnOrigLen(cfg: RopeConfig): float64 =
  if cfg.originalLen > 0: float64(cfg.originalLen)
  else: 2048.0

proc findCorrectionDim(numRotations, dh: int; base, maxPos: float64): float64 =
  ## Dimension de correction YaRN (formule HuggingFace / papier).
  (float64(dh) * ln(maxPos / (numRotations.float64 * 2.0 * PI))) /
    (2.0 * ln(base))

proc yarnCorrectionRange(cfg: RopeConfig; dh: int): (int, int) =
  let maxPos = yarnOrigLen(cfg)
  var low = int(floor(findCorrectionDim(int(cfg.yarnBetaFast), dh, cfg.base, maxPos)))
  var high = int(ceil(findCorrectionDim(int(cfg.yarnBetaSlow), dh, cfg.base, maxPos)))
  low = max(low, 0)
  high = min(high, dh - 1)
  if low > high: swap(low, high)
  (low, high)

proc yarnRamp(i, low, high: int): float64 =
  ## 0 = interpolation pure, 1 = extrapolation pure.
  if low == high:
    if i < low: return 0.0
    else: return 1.0
  result = (float64(i) - float64(low)) / float64(high - low)
  if result < 0.0: result = 0.0
  elif result > 1.0: result = 1.0

proc invFreq*(cfg: RopeConfig; j, dh: int): float64 =
  ## Fréquence inverse pour la paire d'indices (j, j+1), j pair ∈ [0, dh).
  trCheck(j >= 0 and j < dh and j mod 2 == 0, "indice de paire RoPE")
  let dimRatio = float64(j) / float64(dh)
  case cfg.scaling
  of rsNone, rsLinear:
    result = 1.0 / pow(cfg.base, dimRatio)
  of rsNtk:
    result = 1.0 / pow(ntkBase(cfg, dh), dimRatio)
  of rsYarn:
    let baseInv = 1.0 / pow(cfg.base, dimRatio)
    if cfg.scale <= 1.0:
      result = baseInv
    else:
      let (low, high) = yarnCorrectionRange(cfg, dh)
      ## Ramp sur les paires (longueur dh/2), bornes issues de la dim pleine (HF).
      let ramp = yarnRamp(j div 2, low, high)
      let interp = baseInv / cfg.scale
      result = interp * (1.0 - ramp) + baseInv * ramp

proc ropeAngle*(cfg: RopeConfig; pos, j, dh: int): float64 =
  ## Angle rotatif pour la position `pos` et la paire `j`.
  if cfg.base == 0.0: return 0.0
  var p = float64(pos)
  if cfg.scaling == rsLinear and cfg.scale > 0.0:
    p = p / cfg.scale
  p * invFreq(cfg, j, dh)

proc applyRotary*(x: Tensor; heads, dh, offset: int; cfg: RopeConfig;
                  inverse = false; attnFactor = 1.0) =
  ## Applique le RoPE (éventuellement inversé) sur un tenseur [B,T,heads·dh].
  ## `attnFactor` (YaRN) multiplie les amplitudes après rotation (typiquement Q).
  ## `rlAdjacent` : paires (j, j+1). `rlRotateHalf` : moitiés HF Llama / NeoX.
  if cfg.base == 0.0: return
  validateRopeHeadDim(cfg, dh)
  trCheck(x.shape.len == 3 and x.shape[2] == heads * dh, "forme RoPE")
  trCheck(attnFactor > 0.0 and attnFactor < Inf, "attnFactor RoPE")
  let t = x.shape[1]
  let width = heads * dh
  let half = dh div 2
  let xc = x.contiguous
  if xc.basePtr != x.basePtr:
    ## Exiger un buffer contigu mutable (contrat attention).
    trCheck(false, "RoPE exige un tenseur contigu")
  for b in 0..<x.shape[0]:
    for i in 0..<t:
      for h in 0..<heads:
        let base = (b * t + i) * width + h * dh
        case cfg.layout
        of rlAdjacent:
          for j in countup(0, dh - 2, 2):
            let angle = ropeAngle(cfg, offset + i, j, dh)
            let c = cos(angle)
            let s = if inverse: -sin(angle) else: sin(angle)
            let k = base + j
            let u = float64(x.basePtr[k])
            let v = float64(x.basePtr[k + 1])
            var ru = u * c - v * s
            var rv = u * s + v * c
            if attnFactor != 1.0:
              ru *= attnFactor
              rv *= attnFactor
            x.basePtr[k] = Scalar(ru)
            x.basePtr[k + 1] = Scalar(rv)
        of rlRotateHalf:
          ## HF: cos/sin dupliqués sur les deux moitiés ; rotate_half = cat(-x2, x1).
          for j in 0..<half:
            let angle = ropeAngle(cfg, offset + i, 2 * j, dh)
            let c = cos(angle)
            let s = if inverse: -sin(angle) else: sin(angle)
            let u = float64(x.basePtr[base + j])
            let v = float64(x.basePtr[base + half + j])
            var ru = u * c - v * s
            var rv = v * c + u * s
            if attnFactor != 1.0:
              ru *= attnFactor
              rv *= attnFactor
            x.basePtr[base + j] = Scalar(ru)
            x.basePtr[base + half + j] = Scalar(rv)

proc applyRotary*(x: Tensor; heads, dh, offset: int; base: float64;
                  inverse = false) =
  ## Surcharge compatibilité : RoPE classique (base seule).
  applyRotary(x, heads, dh, offset, ropeConfig(base), inverse, 1.0)
