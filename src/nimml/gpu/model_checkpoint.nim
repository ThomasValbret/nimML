## Included by models.nim. Candidate restoration commits by one engine swap.
## Trusted local immutable directories; checksums are not authentication.
import std/[json, os, tempfiles, tables, sha1]
import ../io/safetensors

const
  OpenClCheckpointSchema* = "nimml-opencl-training/v1"
  OpenClClassificationCheckpointSchema* = "nimml-opencl-training/v2"
  OpenClCnnCheckpointSchema* = "nimml-opencl-training/v3"
  OpenClPooledCnnCheckpointSchema* = "nimml-opencl-training/v4"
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
  objective: OpenClLossKind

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

proc cnnMetadata(spec: OpenClCnnSpec): JsonNode =
  result = %*{"input":spec.inputShape,"layers":[]}
  let withPools = cnnPoolCount(spec) > 0
  for layer in spec.layers:
    let node = %*{"shape":layer.weightShape,
      "stride":[layer.config.strideH,layer.config.strideW],
      "padding":[layer.config.paddingH,layer.config.paddingW]}
    if withPools:
      if layer.pooling:
        node["pool"] = %*{"kind":(if layer.pool.kind == oclMaxPool: "max" else: "avg"),
          "kernel":[layer.pool.kernelH,layer.pool.kernelW],
          "stride":[layer.pool.strideH,layer.pool.strideW]}
      else: node["pool"] = newJNull()
    result["layers"].add(node)

proc decodeCnn(root: JsonNode; flattened: int; withPools=false): OpenClCnnSpec =
  checkpointKeys(root,["input","layers"])
  let image = root["input"]
  checkpointRequire(image.kind == JArray and image.len == 3,"CNN input rank")
  for i in 0..<3: result.inputShape[i] = checkpointInt(image[i],1,int(high(cint)))
  let layers = root["layers"]
  checkpointRequire(layers.kind == JArray and layers.len in 1..128,"CNN prefix length")
  for node in layers:
    if withPools: checkpointKeys(node,["shape","stride","padding","pool"])
    else: checkpointKeys(node,["shape","stride","padding"])
    let shape = node["shape"]
    let stride = node["stride"]
    let pad = node["padding"]
    checkpointRequire(shape.kind == JArray and shape.len == 4 and
      stride.kind == JArray and stride.len == 2 and pad.kind == JArray and pad.len == 2,
      "CNN stage geometry rank")
    var stage: OpenClConvStage
    for i in 0..<4: stage.weightShape[i] = checkpointInt(shape[i],1,int(high(cint)))
    stage.config = openClConv2dConfig(
      strideH=checkpointInt(stride[0],1,int(high(cint))),
      strideW=checkpointInt(stride[1],1,int(high(cint))),
      paddingH=checkpointInt(pad[0],0,int(high(cint))),
      paddingW=checkpointInt(pad[1],0,int(high(cint))))
    if withPools and node["pool"].kind != JNull:
      let pool = node["pool"]
      checkpointKeys(pool,["kind","kernel","stride"])
      checkpointRequire(pool["kind"].kind == JString and
        pool["kind"].getStr() in ["max","avg"],"unknown pooling kind")
      let window = pool["kernel"]
      let step = pool["stride"]
      checkpointRequire(window.kind == JArray and window.len == 2 and
        step.kind == JArray and step.len == 2,"pooling geometry rank")
      stage.pooling = true
      stage.pool = openClPool2dConfig(
        checkpointInt(window[0],1,int(high(cint))),
        checkpointInt(window[1],1,int(high(cint))),
        checkpointInt(step[0],1,int(high(cint))),
        checkpointInt(step[1],1,int(high(cint))),
        if pool["kind"].getStr() == "max": oclMaxPool else: oclAvgPool)
    result.layers.add(stage)
  checkpointRequire(not withPools or cnnPoolCount(result) > 0,"v4 requires pooling")
  validateCnnSpec(result,flattened)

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
  checkpointRequire(root.kind == JObject and root.hasKey("schema") and
    root["schema"].kind == JString,"missing checkpoint schema")
  let schema = root["schema"].getStr()
  case schema
  of OpenClCheckpointSchema:
    checkpointKeys(root,["schema","widths","model_name","layer_names","optimizer","step"])
    result.objective = oclMse
  of OpenClClassificationCheckpointSchema:
    checkpointKeys(root,["schema","widths","model_name","layer_names","optimizer","step","loss"])
    checkpointRequire(root["loss"].kind == JString and
      root["loss"].getStr() == "sparse_cross_entropy","unsupported classification loss")
    result.objective = oclSparseCrossEntropy
  of OpenClCnnCheckpointSchema,OpenClPooledCnnCheckpointSchema:
    checkpointKeys(root,["schema","widths","model_name","layer_names","optimizer","step","loss","cnn"])
    checkpointRequire(root["loss"].kind == JString,"CNN objective required")
    case root["loss"].getStr()
    of "mse": result.objective = oclMse
    of "sparse_cross_entropy": result.objective = oclSparseCrossEntropy
    else: raise newException(OpenClError,"OpenCL checkpoint: unsupported CNN loss")
  else: raise newException(OpenClError,"OpenCL checkpoint: unsupported schema")
  let widths = root["widths"]
  checkpointRequire(widths.kind == JArray and widths.len >= 2 and widths.len <= 1025,
                    "layer count")
  for value in widths: result.widths.add(checkpointInt(value,1,int(high(cint))))
  if schema in [OpenClCnnCheckpointSchema,OpenClPooledCnnCheckpointSchema]:
    result.snapshot.cnn = decodeCnn(root["cnn"],result.widths[0],
                                   schema == OpenClPooledCnnCheckpointSchema)
  checkpointRequire(result.objective == oclMse or result.widths[^1] in 2..16_777_216,
                    "invalid classification output width")
  result.name = checkpointName(root["model_name"])
  let names = root["layer_names"]
  let nc = result.snapshot.cnn.layers.len
  let prefix = if nc == 0: 0 else: 2*nc+1+cnnPoolCount(result.snapshot.cnn)
  checkpointRequire(names.kind == JArray and names.len == prefix+2*(result.widths.len-1)-1,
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
  let nc = state.snapshot.cnn.layers.len
  for i in 0..<nc+state.widths.len-1:
    let shape = if i < nc: @(state.snapshot.cnn.layers[i].weightShape)
                else: @[state.widths[i-nc],state.widths[i-nc+1]]
    let no = if i < nc: shape[0] else: shape[1]
    var elements = 1
    for d in shape:
      checkpointRequire(d > 0 and elements <= (maxBytes div 4) div d,"weight exceeds budget")
      elements *= d
    checkpointRequire(elements <= high(int)-no,"shape overflow")
    checkpointRequire(elements+no <= (maxBytes-payload) div (4*copies),"payload budget")
    payload += (elements+no)*4*copies
    result[momentKeys("weight",i)] = shape
    result[momentKeys("bias",i)] = @[no]
    if moments:
      result[momentKeys("first_weight",i)] = shape
      result[momentKeys("second_weight",i)] = shape
      result[momentKeys("first_bias",i)] = @[no]
      result[momentKeys("second_bias",i)] = @[no]

proc checkTensorHeader(path: string; expected: Table[string,seq[int]]; maxBytes: int) =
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
    manifest["schema"].getStr() in [OpenClCheckpointSchema,OpenClClassificationCheckpointSchema,
      OpenClCnnCheckpointSchema,OpenClPooledCnnCheckpointSchema],"manifest schema")
  let tensorPath = path / "tensors.safetensors"
  checkpointRequire(getFileSize(tensorPath) >= 8 and
                    getFileSize(tensorPath) <= int64(maxBytes),"tensor file budget")
  checkpointRequire(getFileSize(path / "state.json") <= checkpointMetaLimit,"metadata budget")
  for (key,name) in [("state_sha1","state.json"),("tensors_sha1","tensors.safetensors")]:
    checkpointRequire(manifest[key].kind == JString and
                      manifest[key].getStr() == $secureHashFile(path / name),"checksum mismatch: " & name)
  let metadata = checkpointJson(path / "state.json",checkpointMetaLimit)
  result = decodeStateMeta(metadata)
  checkpointRequire(metadata["schema"] == manifest["schema"],"state/manifest schema mismatch")
  let expected = expectedStateShapes(result,maxBytes)
  checkTensorHeader(tensorPath,expected,maxBytes)
  let tensors = loadF32(tensorPath,maxBytes=maxBytes,maxHeader=checkpointHeaderLimit)
  checkpointRequire(tensors.len == expected.len,"tensor set changed")
  let moments = result.snapshot.optimizer.config.kind != oclSgd and result.snapshot.optimizer.steps > 0
  for i in 0..<result.snapshot.cnn.layers.len+result.widths.len-1:
    result.snapshot.weights.add(tensors[momentKeys("weight",i)])
    result.snapshot.biases.add(tensors[momentKeys("bias",i)])
    if moments:
      result.snapshot.optimizer.firstWeights.add(tensors[momentKeys("first_weight",i)])
      result.snapshot.optimizer.secondWeights.add(tensors[momentKeys("second_weight",i)])
      result.snapshot.optimizer.firstBiases.add(tensors[momentKeys("first_bias",i)])
      result.snapshot.optimizer.secondBiases.add(tensors[momentKeys("second_bias",i)])
  validateTrainingSnapshot(result.snapshot)

proc saveTrainingCheckpoint*(m: OpenClModel; path: string; maxBytes=256*1024*1024) =
  ## Preserve v1/v2/v3 without pooling. Pooled CNNs require v4, failing closed
  ## in older readers instead of silently resuming a different architecture.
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
  let schema = if cnnPoolCount(m.cnn) > 0: OpenClPooledCnnCheckpointSchema
               elif m.cnn.layers.len > 0: OpenClCnnCheckpointSchema
               elif m.objective == oclMse: OpenClCheckpointSchema
               else: OpenClClassificationCheckpointSchema
  let metadata = %*{"schema":schema,"widths":m.widths,
    "model_name":m.modelName,"layer_names":m.layerNames,"step":state.optimizer.steps,
    "optimizer":{"kind":kind,"beta1":float64(config.beta1),"beta2":float64(config.beta2),
      "epsilon":float64(config.epsilon),"weight_decay":float64(config.weightDecay)}}
  if schema in [OpenClCnnCheckpointSchema,OpenClPooledCnnCheckpointSchema]:
    metadata["cnn"] = cnnMetadata(m.cnn)
    metadata["loss"] = %(if m.objective == oclMse: "mse" else: "sparse_cross_entropy")
  elif m.objective == oclSparseCrossEntropy:
    metadata["loss"] = %"sparse_cross_entropy"
  discard expectedStateShapes(decodeStateMeta(metadata),maxBytes)
  let raw = $metadata
  checkpointRequire(raw.len <= checkpointMetaLimit,"metadata size limit")
  let staging = createTempDir(".nimml-opencl-state-","",parent)
  var published = false
  try:
    writeFile(staging / "state.json",raw)
    saveF32(staging / "tensors.safetensors",stateTensors(state),maxBytes=maxBytes,
            maxHeader=checkpointHeaderLimit)
    let manifest = %*{"schema":schema,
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
  checkpointRequire(not ctx.isClosed,"context is nil or closed")
  let stored = readTrainingCheckpoint(path,maxBytes)
  result = OpenClModel(owner:ctx,widths:stored.widths,modelName:stored.name,
    layerNames:stored.layerNames,objective:stored.objective,cnn:copyCnnSpec(stored.snapshot.cnn))
  result.engine = newOpenClMlpFromState(ctx,stored.snapshot)

proc restoreTrainingCheckpoint*(m: OpenClModel; path: string;
                                maxBytes=256*1024*1024) =
  live(m)
  let stored = readTrainingCheckpoint(path,maxBytes)
  checkpointRequire(stored.widths == m.widths and stored.snapshot.cnn == m.cnn,"architecture mismatch")
  checkpointRequire(stored.objective == m.objective,"training loss mismatch")
  checkpointRequire(stored.snapshot.optimizer.config == optimizerConfig(m.engine),
                    "optimizer configuration mismatch")
  let candidate = newOpenClMlpFromState(m.owner,stored.snapshot)
  let old = m.engine
  m.engine = candidate
  close(old)
