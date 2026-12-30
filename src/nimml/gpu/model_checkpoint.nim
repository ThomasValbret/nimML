## Included by models.nim, to retain a private engine and commit by one swap.
## Trusted local, immutable checkpoint directories; not an authenticated format.
import std/[json, os, tempfiles, tables, sha1]
import ../io/safetensors

const
  OpenClCheckpointSchema* = "nimml-opencl-training/v1"
  checkpointMetaLimit = 1024*1024
  checkpointHeaderLimit = 4*1024*1024
  publishHeader = currentSourcePath().parentDir / "../backend/opencl/checkpoint_publish.h"
  publishSource = currentSourcePath().parentDir / "../backend/opencl/checkpoint_publish.c"
{.compile: publishSource.}
proc publishCheckpoint(staging,destination: cstring): cint
  {.cdecl,importc:"nml_cl_publish_checkpoint",header:publishHeader,raises:[].}

type StoredOpenClState = object
  snapshot: OpenClTrainingSnapshot
  widths: seq[int]
  name: string
  layerNames: seq[string]

proc checkpointRequire(ok: bool; message: string) =
  if not ok: raise newException(OpenClError,"OpenCL checkpoint: " & message)

proc checkpointJson(path: string; limit: int): JsonNode =
  checkpointRequire(fileExists(path) and not symlinkExists(path),"missing or linked metadata")
  let bytes = getFileSize(path)
  checkpointRequire(bytes > 0 and bytes <= int64(limit),"metadata size limit")
  let raw = readFile(path)
  checkpointRequire(raw.len == int(bytes),"metadata changed while reading")
  result = parseJson(raw)
  checkpointRequire(result.kind == JObject,"metadata must be an object")

proc checkpointKeys(node: JsonNode; names: openArray[string]) =
  checkpointRequire(node.kind == JObject and node.len == names.len,"metadata field count")
  for key in names: checkpointRequire(node.hasKey(key),"missing field " & key)

proc checkpointInt(node: JsonNode; minimum,maximum: int): int =
  checkpointRequire(node.kind == JInt,"expected integer")
  let value = node.getBiggestInt()
  checkpointRequire(value >= int64(minimum) and value <= int64(maximum),"integer out of bounds")
  int(value)

proc checkpointFloat(node: JsonNode): float32 =
  checkpointRequire(node.kind in {JInt,JFloat},"expected floating point value")
  let value = node.getFloat()
  checkpointRequire(classify(value) notin {fcNan,fcInf,fcNegInf} and
                    abs(value) <= 3.4028234663852886e38,"nonfinite/out-of-range metadata")
  float32(value)

proc checkpointName(node: JsonNode): string =
  checkpointRequire(node.kind == JString and node.getStr().len <= 4096,"invalid name")
  node.getStr()

proc momentKeys(prefix: string; index: int): string = prefix & "." & $index

proc stateTensors(s: OpenClTrainingSnapshot): Table[string,Tensor] =
  result = initTable[string,Tensor]()
  for i in 0..<s.weights.len:
    result[momentKeys("weight",i)] = s.weights[i]
    result[momentKeys("bias",i)] = s.biases[i]
  for i in 0..<s.optimizer.firstWeights.len:
    result[momentKeys("first_weight",i)] = s.optimizer.firstWeights[i]
    result[momentKeys("second_weight",i)] = s.optimizer.secondWeights[i]
    result[momentKeys("first_bias",i)] = s.optimizer.firstBiases[i]
    result[momentKeys("second_bias",i)] = s.optimizer.secondBiases[i]

proc decodeStateMeta(root: JsonNode): StoredOpenClState =
  checkpointKeys(root,["schema","widths","model_name","layer_names","optimizer","step"])
  checkpointRequire(root["schema"].kind == JString and
                    root["schema"].getStr() == OpenClCheckpointSchema,"unsupported schema")
  let widths = root["widths"]
  checkpointRequire(widths.kind == JArray and widths.len >= 2 and widths.len <= 1025,
                    "layer count")
  for value in widths: result.widths.add(checkpointInt(value,1,int(high(cint))))
  result.name = checkpointName(root["model_name"])
  let names = root["layer_names"]
  checkpointRequire(names.kind == JArray and names.len == 2*(result.widths.len-1)-1,
                    "layer name count")
  for value in names: result.layerNames.add(checkpointName(value))
  let opt = root["optimizer"]
  checkpointKeys(opt,["kind","beta1","beta2","epsilon","weight_decay"])
  checkpointRequire(opt["kind"].kind == JString,"optimizer kind")
  var config: OpenClOptimizerConfig
  case opt["kind"].getStr()
  of "sgd": config.kind = oclSgd
  of "adam": config.kind = oclAdam
  of "adamw": config.kind = oclAdamW
  else: raise newException(OpenClError,"OpenCL checkpoint: unknown optimizer")
  config.beta1 = checkpointFloat(opt["beta1"])
  config.beta2 = checkpointFloat(opt["beta2"])
  config.epsilon = checkpointFloat(opt["epsilon"])
  config.weightDecay = checkpointFloat(opt["weight_decay"])
  # Reuse the public validated constructors, reject ignored SGD options.
  case config.kind
  of oclSgd: checkpointRequire(config == openClSgd(),"noncanonical SGD config")
  of oclAdam: discard openClAdam(config.beta1,config.beta2,config.epsilon,config.weightDecay)
  of oclAdamW: discard openClAdamW(config.beta1,config.beta2,config.epsilon,config.weightDecay)
  result.snapshot.optimizer.config = config
  result.snapshot.optimizer.steps = checkpointInt(root["step"],0,high(int))

proc expectedStateShapes(state: StoredOpenClState; maxBytes: int): Table[string,seq[int]] =
  result = initTable[string,seq[int]]()
  var payload = 0
  let moments = state.snapshot.optimizer.config.kind != oclSgd and
                state.snapshot.optimizer.steps > 0
  let copies = if moments: 3 else: 1
  for i in 0..<state.widths.len-1:
    let ni=state.widths[i]
    let no=state.widths[i+1]
    checkpointRequire(ni <= (maxBytes div sizeof(float32)) div no,"weight exceeds budget")
    let elements = ni*no
    checkpointRequire(elements <= high(int)-no,"shape overflow")
    checkpointRequire(elements+no <= (maxBytes-payload) div (4*copies),"payload budget")
    payload += (elements+no)*4*copies
    result[momentKeys("weight",i)] = @[ni,no]
    result[momentKeys("bias",i)] = @[no]
    if moments:
      result[momentKeys("first_weight",i)] = @[ni,no]
      result[momentKeys("second_weight",i)] = @[ni,no]
      result[momentKeys("first_bias",i)] = @[no]
      result[momentKeys("second_bias",i)] = @[no]

proc checkTensorHeader(path: string; expected: Table[string,seq[int]]; maxBytes: int) =
  ## Reject alternate dtypes/names/shapes before loadF32 could allocate or
  ## convert FP16/BF16. The existing parser then checks offsets/duplicates.
  let size = getFileSize(path)
  checkpointRequire(size >= 8 and size <= int64(maxBytes),"tensor file budget")
  let f = open(path,fmRead)
  try:
    var bytes: array[8,uint8]
    checkpointRequire(f.readBuffer(addr bytes[0],8) == 8,"truncated header")
    var length = 0'u64
    for i in 0..<8: length = length or (uint64(bytes[i]) shl (8*i))
    checkpointRequire(length > 0 and length <= uint64(checkpointHeaderLimit) and
                      length <= uint64(size-8) and (length and 7) == 0,"header budget")
    var raw = newString(int(length))
    checkpointRequire(f.readBuffer(addr raw[0],raw.len) == raw.len,"truncated header")
    let root = parseJson(raw)
    checkpointRequire(root.kind == JObject and root.len == expected.len,"tensor key count")
    for key,shape in expected:
      checkpointRequire(root.hasKey(key),"missing tensor " & key)
      let entry = root[key]
      checkpointKeys(entry,["dtype","shape","data_offsets"])
      checkpointRequire(entry["dtype"].kind == JString and entry["dtype"].getStr() == "F32",
                        "checkpoint tensors must be F32")
      let dims = entry["shape"]
      checkpointRequire(dims.kind == JArray and dims.len == shape.len,"tensor rank")
      for i,d in shape:
        checkpointRequire(checkpointInt(dims[i],1,int(high(cint))) == d,"tensor shape")
  finally: close(f)

proc readTrainingCheckpoint(path: string; maxBytes: int): StoredOpenClState =
  checkpointRequire(maxBytes >= 8 and path.len > 0 and dirExists(path) and
                    not symlinkExists(path),"invalid checkpoint directory or budget")
  var entries = 0
  for kind,entry in walkDir(path):
    checkpointRequire(kind == pcFile and extractFilename(entry) in
                      ["state.json","tensors.safetensors","manifest.json"],
                      "unexpected or linked checkpoint entry")
    inc entries
  checkpointRequire(entries == 3,"incomplete checkpoint")
  let manifest = checkpointJson(path / "manifest.json",4096)
  checkpointKeys(manifest,["schema","state_sha1","tensors_sha1"])
  checkpointRequire(manifest["schema"].kind == JString and
                    manifest["schema"].getStr() == OpenClCheckpointSchema,"manifest schema")
  let tensorPath = path / "tensors.safetensors"
  checkpointRequire(getFileSize(tensorPath) >= 8 and
                    getFileSize(tensorPath) <= int64(maxBytes),"tensor file budget")
  checkpointRequire(getFileSize(path / "state.json") <= checkpointMetaLimit,"metadata budget")
  for (key,name) in [("state_sha1","state.json"),("tensors_sha1","tensors.safetensors")]:
    checkpointRequire(manifest[key].kind == JString and
                      manifest[key].getStr() == $secureHashFile(path / name),"checksum mismatch: " & name)
  result = decodeStateMeta(checkpointJson(path / "state.json",checkpointMetaLimit))
  let expected = expectedStateShapes(result,maxBytes)
  checkTensorHeader(tensorPath,expected,maxBytes)
  let tensors = loadF32(tensorPath,maxBytes=maxBytes,maxHeader=checkpointHeaderLimit)
  checkpointRequire(tensors.len == expected.len,"tensor set changed")
  let moments = result.snapshot.optimizer.config.kind != oclSgd and result.snapshot.optimizer.steps > 0
  for i in 0..<result.widths.len-1:
    result.snapshot.weights.add(tensors[momentKeys("weight",i)])
    result.snapshot.biases.add(tensors[momentKeys("bias",i)])
    if moments:
      result.snapshot.optimizer.firstWeights.add(tensors[momentKeys("first_weight",i)])
      result.snapshot.optimizer.secondWeights.add(tensors[momentKeys("second_weight",i)])
      result.snapshot.optimizer.firstBiases.add(tensors[momentKeys("first_bias",i)])
      result.snapshot.optimizer.secondBiases.add(tensors[momentKeys("second_bias",i)])
  validateTrainingSnapshot(result.snapshot)

proc saveTrainingCheckpoint*(m: OpenClModel; path: string; maxBytes=256*1024*1024) =
  ## Immutable new directory. No overwrite; atomic same-parent publication.
  ## Weights + moments + config + committed step, NOT data order or LR schedule.
  live(m)
  checkpointRequire(maxBytes >= 8 and path.len > 0,"invalid path or budget")
  let destination = normalizedPath(absolutePath(path))
  let parent = parentDir(destination)
  checkpointRequire(dirExists(parent) and not fileExists(destination) and
                    not dirExists(destination) and not symlinkExists(destination),"destination already exists or parent missing")
  let state = snapshotTraining(m.engine)
  let config = state.optimizer.config
  let kind = case config.kind
             of oclSgd: "sgd"
             of oclAdam: "adam"
             of oclAdamW: "adamw"
  let metadata = %*{"schema":OpenClCheckpointSchema,"widths":m.widths,
    "model_name":m.modelName,"layer_names":m.layerNames,"step":state.optimizer.steps,
    "optimizer":{"kind":kind,"beta1":float64(config.beta1),"beta2":float64(config.beta2),
      "epsilon":float64(config.epsilon),"weight_decay":float64(config.weightDecay)}}
  discard expectedStateShapes(decodeStateMeta(metadata),maxBytes)
  let raw = $metadata
  checkpointRequire(raw.len <= checkpointMetaLimit,"metadata size limit")
  let staging = createTempDir(".nimml-opencl-state-","",parent)
  var published = false
  try:
    writeFile(staging / "state.json",raw)
    saveF32(staging / "tensors.safetensors",stateTensors(state),maxBytes=maxBytes,
            maxHeader=checkpointHeaderLimit)
    let manifest = %*{"schema":OpenClCheckpointSchema,
      "state_sha1": $secureHashFile(staging / "state.json"),
      "tensors_sha1": $secureHashFile(staging / "tensors.safetensors")}
    writeFile(staging / "manifest.json",$manifest)
    let status = publishCheckpoint(staging.cstring,destination.cstring)
    if status != 0:
      raise newException(IOError,"OpenCL checkpoint publish failed (errno " & $status & ")")
    published = true
  finally:
    if not published and dirExists(staging): removeDir(staging)

proc loadOpenClTrainingCheckpoint*(ctx: OpenClContext; path: string;
                                   maxBytes=256*1024*1024): OpenClModel =
  ## Load a NEW model with optimizer history. No random initialization or fallback.
  checkpointRequire(not ctx.isClosed,"context is nil or closed")
  let stored = readTrainingCheckpoint(path,maxBytes)
  result = OpenClModel(owner:ctx,widths:stored.widths,modelName:stored.name,
                       layerNames:stored.layerNames)
  result.engine = newOpenClMlpFromState(ctx,stored.snapshot)

proc restoreTrainingCheckpoint*(m: OpenClModel; path: string;
                                maxBytes=256*1024*1024) =
  ## In-place model identity, staged engine replacement. Exclusive access only.
  ## Preserve current naming; require the same topology AND optimizer config.
  live(m)
  let stored = readTrainingCheckpoint(path,maxBytes)
  checkpointRequire(stored.widths == m.widths,"architecture mismatch")
  checkpointRequire(stored.snapshot.optimizer.config == optimizerConfig(m.engine),
                    "optimizer configuration mismatch")
  let candidate = newOpenClMlpFromState(m.owner,stored.snapshot)
  # All allocations, validation and fallible device calls are complete.
  let old = m.engine
  m.engine = candidate
  close(old)
