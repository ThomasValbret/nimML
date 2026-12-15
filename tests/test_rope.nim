## Qualification RoPE : extraction, NTK, linéaire, YaRN, gradients attention.
import std/math
import nimml

setGlobalSeed(7)

proc close(a, b: float64; atol = 1e-5, rtol = 1e-5): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc fillSin(shape: openArray[int]; scale = 0.25): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.17))

block config_validation:
  doAssert ropeDisabled().base == 0.0
  let c = ropeConfig(10000.0)
  doAssert c.scaling == rsNone and c.scale == 1.0
  let ntk = ropeConfig(10000.0, rsNtk, scale = 4.0)
  doAssert ntkBase(ntk, 8) > ntk.base
  let yarn = ropeConfig(10000.0, rsYarn, scale = 4.0, originalLen = 512)
  doAssert yarnAttnFactor(yarn) > 1.0
  doAssert yarnAttnFactor(ropeConfig(10000.0)) == 1.0

block classic_matches_legacy_formula:
  ## applyRotary(base) ≡ angle = pos / base^(j/dh)
  let dh = 4
  let x = fillSin([1, 3, 2 * dh])
  let y = trCopy(x)
  applyRotary(x, 2, dh, 0, 10000.0)
  for b in 0..<1:
    for i in 0..<3:
      for h in 0..<2:
        for j in countup(0, dh - 2, 2):
          let angle = float64(i) / pow(10000.0, float64(j) / float64(dh))
          let c = cos(angle)
          let s = sin(angle)
          let k = (b * 3 + i) * (2 * dh) + h * dh + j
          let u = float64(y.basePtr[k])
          let v = float64(y.basePtr[k + 1])
          doAssert close(float64(x.basePtr[k]), u * c - v * s)
          doAssert close(float64(x.basePtr[k + 1]), u * s + v * c)

block rotate_half_neox_layout:
  ## Llama HF: q' = q*cos + rotate_half(q)*sin with duplicated half-angles.
  let dh = 4
  let half = dh div 2
  let x = fillSin([1, 2, dh])
  let y = trCopy(x)
  applyRotary(x, 1, dh, 0, ropeConfig(10000.0, layout = rlRotateHalf))
  for i in 0..<2:
    for j in 0..<half:
      let angle = float64(i) / pow(10000.0, float64(2 * j) / float64(dh))
      let c = cos(angle)
      let s = sin(angle)
      let u = float64(y.basePtr[i * dh + j])
      let v = float64(y.basePtr[i * dh + half + j])
      doAssert close(float64(x.basePtr[i * dh + j]), u * c - v * s)
      doAssert close(float64(x.basePtr[i * dh + half + j]), v * c + u * s)
  doAssert ropeConfig(10000.0).layout == rlAdjacent

block inverse_is_orthogonal:
  let x = fillSin([2, 4, 8])
  let orig = trCopy(x)
  let cfg = ropeConfig(10000.0, rsNtk, scale = 2.0)
  applyRotary(x, 2, 4, 1, cfg)
  applyRotary(x, 2, 4, 1, cfg, inverse = true)
  for i in 0..<x.numel:
    doAssert close(float64(x.basePtr[i]), float64(orig.basePtr[i]), 1e-5, 1e-5)

block linear_scales_position:
  let cfg = ropeConfig(10000.0, rsLinear, scale = 2.0)
  doAssert close(ropeAngle(cfg, 10, 0, 4), ropeAngle(ropeConfig(10000.0), 5, 0, 4))

block ntk_changes_base_not_position:
  let plain = ropeConfig(10000.0)
  let ntk = ropeConfig(10000.0, rsNtk, scale = 4.0)
  ## Même position, fréquences différentes (base effective plus grande → angle plus petit).
  doAssert abs(ropeAngle(ntk, 100, 2, 8)) < abs(ropeAngle(plain, 100, 2, 8))

block yarn_blend_and_attn:
  let yarn = ropeConfig(10000.0, rsYarn, scale = 8.0, originalLen = 256)
  let plain = ropeConfig(10000.0)
  ## Basses fréquences (j grand) plus interpolées → |invFreq| plus petit.
  doAssert abs(invFreq(yarn, 6, 8)) < abs(invFreq(plain, 6, 8)) + 1e-12
  doAssert yarnAttnFactor(yarn) > 1.05

block attention_rope_config_and_grad:
  let rope = ropeConfig(10000.0, rsYarn, scale = 2.0, originalLen = 64)
  let a = attention(8, 2, 1, true, rope = rope)
  doAssert a.ropeBase == 10000.0
  doAssert a.rope.scaling == rsYarn
  a.training = true
  let x = fillSin([1, 4, 8], 0.3)
  let y = forward(a, x)
  for i in 0..<y.numel:
    doAssert float64(y.basePtr[i]) > -Inf and float64(y.basePtr[i]) < Inf
  let g = fillSin(y.shape, 0.5)
  let dx = backward(a, g)
  for i in 0..<dx.numel:
    doAssert float64(dx.basePtr[i]) > -Inf and float64(dx.basePtr[i]) < Inf

block set_rope_ntk_smoke:
  let a = attention(8, 2, 1, true, ropeBase = 10000.0)
  setRope(a, ropeConfig(10000.0, rsNtk, scale = 4.0))
  doAssert a.rope.scaling == rsNtk
  a.training = false
  discard forward(a, fillSin([1, 3, 8]))

block transformer_config_rope:
  var cfg = transformerConfig(8, 2, 16, true)
  cfg.rope = ropeConfig(10000.0, rsLinear, scale = 2.0)
  let blk = transformerBlock(cfg)
  doAssert blk.attn.rope.scaling == rsLinear
  doAssert blk.attn.ropeBase == 10000.0

echo "test_rope: ok"
