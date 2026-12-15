## Sérialisation modèle d'inférence compact — format `nimml-compact-v1`.
##
## Parallèle à `nimml-ckpt-v2` (entraînement) : **aucun** delta manifeste v2,
## pas d'optimiseur. Réutilise `atomic_fs` + `hash_sha256`.
##
## Disposition :
##   <path>.nimmlcompact/
##     META.json
##     residual.safetensors   # embeddings / normes / position (F32)
##     scales_bias.safetensors
##     codes.bin              # payloads INT8 packed ou INT4 codes
import std/[json, os, strutils, tables]
import ../core/[alloc, tensor]
import ../nn/layer
import ../nn/transformer_models
import ../nn/architectures/transformer/blocks
import ../backend/quantization
import ./safetensors
import ./hash_sha256
import ./atomic_fs

const
  CompactFormat* = "nimml-compact-v1"
  CompactLibVersion* = "0.1.0"
  MetaName = "META.json"
  ResidualName = "residual.safetensors"
  ScalesBiasName = "scales_bias.safetensors"
  CodesName = "codes.bin"

proc compactDirFor*(path: string): string =
  ## Stem API → répertoire `*.nimmlcompact`.
  if path.endsWith(".nimmlcompact"): return path
  if path.endsWith(".safetensors"):
    return path[0 ..< path.len - ".safetensors".len] & ".nimmlcompact"
  path & ".nimmlcompact"

proc resolveCompactDir*(path: string): string =
  let d = compactDirFor(path)
  if dirExists(d): return d
  let old = d & ".old"
  if dirExists(old): return old
  if dirExists(path): return path
  raise newException(IOError, "compact inference introuvable: " & path)

proc check(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

proc copyTensor(t: Tensor): Tensor =
  result = empty(t.shape)
  result.copyInto(t)

proc addProj(list: var seq[(string, QuantLinearLayer)]; key: string; q: Layer) =
  if q != nil:
    list.add((key, toQuantLinear(q)))

proc collectQuantProjections(m: LanguageModelLayer): seq[(string, QuantLinearLayer)] =
  for i, b in m.backbone.blocks:
    let p = "blocks." & $i
    addProj(result, p & ".attn.q", b.attn.qQuant)
    addProj(result, p & ".attn.k", b.attn.kQuant)
    addProj(result, p & ".attn.v", b.attn.vQuant)
    addProj(result, p & ".attn.o", b.attn.oQuant)
    let ff = requireDenseFfn(b)
    addProj(result, p & ".ff.up", ff.upQuant)
    if ff.gateQuant != nil:
      addProj(result, p & ".ff.gate", ff.gateQuant)
    addProj(result, p & ".ff.down", ff.downQuant)
  addProj(result, "head", m.headQuant)

proc collectResidualF32(m: LanguageModelLayer): Table[string, Tensor] =
  ## Embeddings, position (si apprise), normes — hors projections quantifiées.
  result = initTable[string, Tensor]()
  let emb = m.backbone.embedding
  check(emb.params.len >= 1 and emb.params[0] != nil, "embedding weights")
  result["backbone.embedding.weight"] = emb.params[0]
  let pos = m.backbone.position
  if pos.params.len > 0 and pos.params[0] != nil:
    result["backbone.position.weight"] = pos.params[0]
  for i, b in m.backbone.blocks:
    let pref = "blocks." & $i
    for pi, p in b.norm1.params:
      if p != nil: result[pref & ".norm1.p" & $pi] = p
    for pi, p in b.norm2.params:
      if p != nil: result[pref & ".norm2.p" & $pi] = p
  for pi, p in m.backbone.norm.params:
    if p != nil: result["backbone.norm.p" & $pi] = p

proc packCodesPayload(q: QuantLinearLayer): tuple[data: string, packed: bool] =
  ## INT8 compact → bytes de `packedI8` ; sinon `codes` uint8.
  if q.bits == 8 and q.packedI8.len == q.inF * q.outF:
    result.packed = true
    result.data = newString(q.packedI8.len)
    for i, v in q.packedI8:
      result.data[i] = char(cast[uint8](v))
  else:
    result.packed = false
    result.data = newString(q.codes.len)
    for i, v in q.codes:
      result.data[i] = char(v)

proc writeBinaryFile(path, data: string) =
  var f: File
  check(open(f, path, fmWrite), "write " & path)
  try:
    if data.len > 0:
      check(f.writeBuffer(addr data[0], data.len) == data.len, "short write " & path)
  finally:
    close(f)

proc readBinaryFile(path: string): string =
  var f: File
  check(open(f, path, fmRead), "read " & path)
  try:
    let n = f.getFileSize.int
    result = newString(n)
    if n > 0:
      check(f.readBuffer(addr result[0], n) == n, "short read " & path)
  finally:
    close(f)

proc archJson(m: LanguageModelLayer): JsonNode =
  let cfg = m.backbone.cfg
  let pos = m.backbone.position
  %*{
    "kind": "languageModel",
    "vocab": m.backbone.embedding.vocab,
    "maxLen": pos.maxLen,
    "depth": m.backbone.blocks.len,
    "d": cfg.d,
    "heads": cfg.heads,
    "kvHeads": cfg.kvHeads,
    "hidden": cfg.hidden,
    "causal": cfg.causal,
    "padId": m.backbone.embedding.padId,
    "posKind": $pos.kind,
    "tiedEmbeddings": m.tiedEmbeddings
  }

proc validateArch(m: LanguageModelLayer, arch: JsonNode) =
  check(arch["kind"].getStr() == "languageModel", "architecture kind")
  check(arch["vocab"].getInt() == m.backbone.embedding.vocab, "vocab mismatch")
  check(arch["depth"].getInt() == m.backbone.blocks.len, "depth mismatch")
  check(arch["d"].getInt() == m.backbone.cfg.d, "d mismatch")
  check(arch["heads"].getInt() == m.backbone.cfg.heads, "heads mismatch")
  check(arch["hidden"].getInt() == m.backbone.cfg.hidden, "hidden mismatch")
  check(arch["maxLen"].getInt() == m.backbone.position.maxLen, "maxLen mismatch")

proc saveCompactInference*(m: LanguageModelLayer; path: string) =
  ## Publie un répertoire `*.nimmlcompact` (atomique). Exige `compactInference`.
  check(m != nil, "nil language model")
  check(m.compactInference, "saveCompactInference requires freezeForInference first")
  check(languageModelUsesQuant(m), "no QuantLinear overlays")
  let finalDir = compactDirFor(path)
  let staging = stagingDirName(finalDir)
  if dirExists(staging): removeDir(staging)
  createDir(staging)
  try:
    let projs = collectQuantProjections(m)
    check(projs.len > 0, "empty projections")
    var scalesBias = initTable[string, Tensor]()
    var codesBlob = ""
    var projMeta = newJArray()
    for (key, q) in projs:
      let payload = packCodesPayload(q)
      let off = codesBlob.len
      codesBlob.add(payload.data)
      scalesBias[key & ".scales"] = zeros([q.outF])
      for j in 0..<q.outF:
        scalesBias[key & ".scales"].basePtr[j] = q.scales[j]
      scalesBias[key & ".bias"] = copyTensor(q.bias)
      projMeta.add(%*{
        "key": key,
        "inF": q.inF,
        "outF": q.outF,
        "bits": q.bits,
        "packed": payload.packed,
        "codesOffset": off,
        "codesLen": payload.data.len
      })
    let residual = collectResidualF32(m)
    let residualPath = staging / ResidualName
    let scalesPath = staging / ScalesBiasName
    let codesPath = staging / CodesName
    saveF32(residualPath, residual)
    saveF32(scalesPath, scalesBias)
    writeBinaryFile(codesPath, codesBlob)
    maybeFail("compact.afterPayload")
    fsyncPath(residualPath)
    fsyncPath(scalesPath)
    fsyncPath(codesPath)
    var files = %*{
      ResidualName: %*{"sha256": sha256File(residualPath),
                       "size": getFileSize(residualPath).int},
      ScalesBiasName: %*{"sha256": sha256File(scalesPath),
                         "size": getFileSize(scalesPath).int},
      CodesName: %*{"sha256": sha256File(codesPath),
                    "size": getFileSize(codesPath).int}
    }
    let meta = %*{
      "format": CompactFormat,
      "libVersion": CompactLibVersion,
      "hashAlgo": "sha256",
      "architecture": archJson(m),
      "projections": projMeta,
      "files": files
    }
    let metaPath = staging / MetaName
    writeFileAtomic(metaPath, $meta)
    publishDirectoryAtomic(staging, finalDir)
  except CatchableError:
    if dirExists(staging):
      try: removeDir(staging)
      except CatchableError: discard
    raise

proc installProjection(m: LanguageModelLayer; key: string; q: QuantLinearLayer) =
  if key == "head":
    m.headQuant = q
    return
  if not key.startsWith("blocks."):
    raise newException(ValueError, "unknown projection key: " & key)
  let rest = key["blocks.".len .. ^1]
  let dot = rest.find('.')
  check(dot > 0, "bad block key")
  let bi = parseInt(rest[0 ..< dot])
  check(bi >= 0 and bi < m.backbone.blocks.len, "block index")
  let suffix = rest[(dot+1) .. ^1]
  let b = m.backbone.blocks[bi]
  case suffix
  of "attn.q": b.attn.qQuant = q
  of "attn.k": b.attn.kQuant = q
  of "attn.v": b.attn.vQuant = q
  of "attn.o": b.attn.oQuant = q
  of "ff.up": requireDenseFfn(b).upQuant = q
  of "ff.gate": requireDenseFfn(b).gateQuant = q
  of "ff.down": requireDenseFfn(b).downQuant = q
  else:
    raise newException(ValueError, "unknown projection key: " & key)

proc applyResidualF32(m: LanguageModelLayer; tensors: Table[string, Tensor]) =
  proc put(dst: Tensor; key: string) =
    check(tensors.hasKey(key), "residual manquant: " & key)
    check(tensors[key].shape == dst.shape, "residual shape " & key)
    dst.copyInto(tensors[key])
  put(m.backbone.embedding.params[0], "backbone.embedding.weight")
  if m.backbone.position.params.len > 0 and m.backbone.position.params[0] != nil:
    put(m.backbone.position.params[0], "backbone.position.weight")
  for i, b in m.backbone.blocks:
    let pref = "blocks." & $i
    for pi, p in b.norm1.params:
      if p != nil: put(p, pref & ".norm1.p" & $pi)
    for pi, p in b.norm2.params:
      if p != nil: put(p, pref & ".norm2.p" & $pi)
  for pi, p in m.backbone.norm.params:
    if p != nil: put(p, "backbone.norm.p" & $pi)

proc decodePackedI8(raw: string): seq[int8] =
  result = newSeq[int8](raw.len)
  for i, c in raw:
    result[i] = cast[int8](uint8(ord(c)))

proc decodeCodes(raw: string): seq[uint8] =
  result = newSeq[uint8](raw.len)
  for i, c in raw:
    result[i] = uint8(ord(c))

proc loadCompactInference*(m: LanguageModelLayer; path: string) =
  ## Charge un `nimml-compact-v1` dans un LM **déjà construit** (arch compatible).
  ## Pose les overlays, résidus F32, puis `sealLanguageModelCompact`.
  check(m != nil, "nil language model")
  check(not m.tiedEmbeddings, "tied embeddings unsupported")
  check(m.loraHead == nil, "detach LoRA/QLoRA before load")
  let dir = resolveCompactDir(path)
  let metaPath = dir / MetaName
  check(fileExists(metaPath), "META.json manquant")
  let meta = parseJson(readFile(metaPath))
  check(meta["format"].getStr() == CompactFormat, "format compact")
  validateArch(m, meta["architecture"])
  let files = meta["files"]
  for name in [ResidualName, ScalesBiasName, CodesName]:
    let fp = dir / name
    check(fileExists(fp), "fichier manquant: " & name)
    let expect = files[name]["sha256"].getStr()
    let got = sha256File(fp)
    check(got == expect, "sha256 mismatch: " & name)
  let residual = loadF32(dir / ResidualName)
  let scalesBias = loadF32(dir / ScalesBiasName)
  let codesBlob = readBinaryFile(dir / CodesName)
  applyResidualF32(m, residual)
  ## Installer overlays avant seal (le seal libère les F32 des projections).
  for node in meta["projections"]:
    let key = node["key"].getStr()
    let inF = node["inF"].getInt()
    let outF = node["outF"].getInt()
    let bits = node["bits"].getInt()
    let packed = node["packed"].getBool()
    let off = node["codesOffset"].getInt()
    let n = node["codesLen"].getInt()
    check(off >= 0 and n >= 0 and off + n <= codesBlob.len, "codes span")
    let slice = codesBlob[off ..< off + n]
    let scaleKey = key & ".scales"
    let biasKey = key & ".bias"
    check(scalesBias.hasKey(scaleKey) and scalesBias.hasKey(biasKey),
          "scales/bias manquants: " & key)
    var scales = newSeq[Scalar](outF)
    let st = scalesBias[scaleKey]
    check(st.numel == outF, "scales numel")
    for j in 0..<outF: scales[j] = st.basePtr[j]
    let bias = copyTensor(scalesBias[biasKey])
    var q: QuantLinearLayer
    if bits == 8 and packed:
      q = quantLinearFromPacked(inF, outF, bits, decodePackedI8(slice), @[],
                                scales, bias)
    else:
      q = quantLinearFromPacked(inF, outF, bits, @[], decodeCodes(slice),
                                scales, bias)
    installProjection(m, key, q)
  ## Si déjà compact (rechargement), overlays remplacés ; forcer reseal soft.
  if m.compactInference:
    m.compactInference = false
  sealLanguageModelCompact(m)
