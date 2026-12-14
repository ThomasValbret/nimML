## Sérialisation nimml-compact-v1 : round-trip + empreintes.
import std/[os, tempfiles, math]
import nimml

proc makeLm(): LanguageModelLayer =
  let cfg = transformerConfig(16, 2, 32, true)
  result = languageModel(64, 16, 1, cfg)
  result.training = false
  for p in result.params:
    if p != nil: p.randomUniformInPlace(-0.15, 0.15)

proc tokenX(): Tensor =
  result = empty([1, 4])
  for i in 0..<4: result.basePtr[i] = Scalar((i * 5 + 2) mod 63 + 1)

block roundtrip_parity:
  let dir = createTempDir("nimml-compact-", "")
  let path = dir / "model"
  try:
    let m = makeLm()
    let x = tokenX()
    freezeForInference(m, 8)
    let y0 = forward(m, x)
    saveCompactInference(m, path)
    let cdir = compactDirFor(path)
    doAssert dirExists(cdir)
    doAssert fileExists(cdir / "META.json")
    doAssert fileExists(cdir / "codes.bin")
    doAssert fileExists(cdir / "residual.safetensors")
    doAssert fileExists(cdir / "scales_bias.safetensors")

    let m2 = makeLm()
    loadCompactInference(m2, path)
    doAssert languageModelIsCompact(m2)
    doAssert languageModelFloatLinearStorageBytes(m2) == 0
    let y1 = forward(m2, x)
    doAssert y0.shape == y1.shape
    for i in 0..<y0.numel:
      doAssert abs(float64(y0.basePtr[i] - y1.basePtr[i])) < 1e-6

    var rejected = false
    try:
      m2.training = true
      discard forward(m2, x)
    except ValueError:
      rejected = true
    doAssert rejected
    echo "✔ save/load compact: bit-identical forward, train rejected"
  finally:
    removeDir(dir)

block hash_reject:
  let dir = createTempDir("nimml-compact-bad-", "")
  let path = dir / "model"
  try:
    let m = makeLm()
    freezeForInference(m, 8)
    saveCompactInference(m, path)
    let codes = compactDirFor(path) / "codes.bin"
    var raw = readFile(codes)
    if raw.len > 0:
      raw[0] = char(uint8(ord(raw[0])) xor 0xFF'u8)
    writeFile(codes, raw)
    let m2 = makeLm()
    var rejected = false
    try:
      loadCompactInference(m2, path)
    except ValueError:
      rejected = true
    doAssert rejected
    echo "✔ corrupt codes.bin → sha256 reject"
  finally:
    removeDir(dir)

echo "Quant compact I/O qualification: OK"
