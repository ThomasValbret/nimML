## T17–T18 qualification: tokenizer, quantization, SafeTensors F32.
import std/[math, os, tempfiles, tables]
import nimml

block bpe:
  let text = "Bonjour, monde ! café 🐈"
  let b = trainByteBpe([text, text, text], 280)
  doAssert b.decode(b.encode(text)) == text
  doAssert b.pieces.len > 256
  let c = trainByteBpe([text, text, text], 280)
  doAssert c.pieces == b.pieces
  doAssert c.encode(text) == b.encode(text)

block wordpiece:
  let w = wordPiece(["[UNK]", "bon", "##jour", "café"])
  doAssert w.encode("bonjour café") == @[1, 2, 3]
  doAssert w.decode(@[1, 2, 3]) == "bonjour café"
  doAssert w.encode("inconnu") == @[0]

block quantized:
  let l = seqLinear(7, 5)
  l.training = false
  let x = empty([2, 3, 7])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(0.5*sin(float64(i+1)))
  let y = forward(l, x)
  for bits in [8, 4]:
    let q = quantizedLinear(l, bits)
    let z = forward(q, x)
    doAssert y.shape == z.shape
    # Analytic per-output error bound from rounding of weights.
    let qmax = if bits == 8: 127.0 else: 7.0
    for r in 0..<6:
      for j in 0..<5:
        var mx, sumAbs: float64
        for i in 0..<7:
          mx = max(mx, abs(float64(l.params[0].basePtr[i*5+j])))
          sumAbs += abs(float64(x.basePtr[r*7+i]))
        let bound = 0.5*mx/qmax*sumAbs+1e-5
        doAssert abs(float64(y.basePtr[r*5+j])-float64(z.basePtr[r*5+j])) <= bound
    var rejected = false
    try: discard backward(q, ones(z.shape))
    except ValueError: rejected = true
    doAssert rejected

block checkpoint:
  let dir = createTempDir("nimml-transformer-", "")
  let path = dir / "weights.safetensors"
  let broken = dir / "broken.safetensors"
  try:
    let cfg = transformerConfig(4, 2, 6, true)
    let m = languageModel(8, 8, 1, cfg)
    m.training = false
    let x = empty([1, 3])
    x.basePtr[0] = 1; x.basePtr[1] = 2; x.basePtr[2] = 3
    let before = forward(m, x)
    saveF32(path, layerWeights(m))
    let state = loadF32(path)
    doAssert state.len == m.params.len
    for p in m.params: p.fill(0)
    restoreLanguageWeights(m, state)
    let after = forward(m, x)
    for i in 0..<after.numel:
      doAssert abs(float64(before.basePtr[i])-float64(after.basePtr[i])) < 1e-6
    let raw = readFile(path)
    writeFile(broken, raw[0..<raw.len-1])
    var rejected = false
    try: discard loadF32(broken)
    except ValueError: rejected = true
    doAssert rejected
  finally:
    if fileExists(path): removeFile(path)
    if fileExists(broken): removeFile(broken)
    removeDir(dir)

echo "Transformer IO qualification candidate: all tests passed"
