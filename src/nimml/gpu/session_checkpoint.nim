## Included by training_session.nim. A separate outer format composes the
## existing model checkpoint without altering its v1 schema or inference IO.
proc sessionManifest(path: string): JsonNode =
  %*{"schema":OpenClSessionSchema,
    "session_sha256":sha256File(path / "session.json"),
    "model_state_sha256":sha256File(path / "model" / "state.json"),
    "model_tensors_sha256":sha256File(path / "model" / "tensors.safetensors"),
    "model_manifest_sha256":sha256File(path / "model" / "manifest.json")}

proc saveTrainingSessionCheckpoint*(s: OpenClTrainingSession; path: string;
                                    maxBytes=256*1024*1024) =
  ## No overwrite. Outer atomic publication covers model + data-order state.
  ## Dataset bytes remain caller-owned on disk and must be supplied at load.
  let state = liveSession(s)
  checkpointRequire(maxBytes >= 8 and path.len > 0,"invalid session path/budget")
  let destination = normalizedPath(absolutePath(path))
  let parent = parentDir(destination)
  checkpointRequire(dirExists(parent) and not fileExists(destination) and
    not dirExists(destination) and not symlinkExists(destination),"session destination exists or parent missing")
  let raw = $sessionStateToJson(s)
  checkpointRequire(raw.len <= sessionMetaLimit,"session metadata budget")
  let staging = createTempDir(".nimml-opencl-session-","",parent)
  var published = false
  try:
    saveTrainingCheckpoint(state.model,staging / "model",maxBytes)
    writeFile(staging / "session.json",raw)
    writeFile(staging / "manifest.json",$sessionManifest(staging))
    let status = publishCheckpoint(staging.cstring,destination.cstring)
    if status != 0:
      raise newException(IOError,"OpenCL session publish failed (errno " & $status & ")")
    published = true
  finally:
    if not published and dirExists(staging): removeDir(staging)

proc readSessionMeta(path: string; maxBytes: int): JsonNode =
  checkpointRequire(maxBytes >= 8 and path.len > 0 and dirExists(path) and
    not symlinkExists(path),"invalid session checkpoint")
  var entries = 0
  for kind,entry in walkDir(path):
    let name = extractFilename(entry)
    checkpointRequire((name == "model" and kind == pcDir) or
      (name in ["session.json","manifest.json"] and kind == pcFile),
      "unexpected/linked session entry")
    inc entries
  checkpointRequire(entries == 3,"incomplete session checkpoint")
  # Bound every file before hashing, and reject links before following them.
  for (name,limit) in [("session.json",sessionMetaLimit),
      ("model/state.json",checkpointMetaLimit),("model/manifest.json",4096),
      ("model/tensors.safetensors",maxBytes)]:
    checkpointRequire(fileExists(path / name) and not symlinkExists(path / name) and
      getFileSize(path / name) > 0 and getFileSize(path / name) <= int64(limit),
      "session component size/type: " & name)
  let manifest = checkpointJson(path / "manifest.json",4096)
  checkpointKeys(manifest,["schema","session_sha256","model_state_sha256",
    "model_tensors_sha256","model_manifest_sha256"])
  checkpointRequire(manifest == sessionManifest(path),"session checksum/schema mismatch")
  result = checkpointJson(path / "session.json",sessionMetaLimit)

proc decodeSession(root: JsonNode; stored: StoredOpenClState; x,y: Tensor;
                   maxDataBytes: int): OpenClSessionState =
  checkpointKeys(root,["schema","x_shape","y_shape","data_sha256","batch_size",
    "shuffle","epoch","cursor","initial_step","learning_rate","indices","rng",
    "seen","weighted_loss"])
  checkpointRequire(root["schema"].kind == JString and
    root["schema"].getStr() == OpenClSessionSchema,"unsupported session schema")
  let data = ownedSessionData(x,y,stored.widths,maxDataBytes)
  checkpointRequire(root["x_shape"] == %(data.x.shape) and root["y_shape"] == %(data.y.shape),
    "session dataset geometry mismatch")
  checkpointRequire(root["data_sha256"].kind == JString and
    root["data_sha256"].getStr() == data.key,"session dataset content/order mismatch")
  let rows = data.x.shape[0]
  let size = checkpointInt(root["batch_size"],1,rows)
  checkpointRequire(root["shuffle"].kind == JBool,"invalid shuffle flag")
  let random = Rng()
  let randomState = root["rng"]
  checkpointKeys(randomState,["state","inc","spareGauss","hasSpareGauss"])
  for key in ["state","inc"]:
    checkpointRequire(randomState[key].kind == JString and
      randomState[key].getStr().len in 1..20,"invalid bounded PCG state")
  rngFromJson(random,randomState)
  checkpointRequire(not random.hasSpareGauss and random.spareGauss == 0,
    "session shuffle RNG must not carry Gaussian state")
  let dl = sessionLoader(data.x,data.y,size,root["shuffle"].getBool(),random)
  dl.epoch = checkpointInt(root["epoch"],1,high(int))
  dl.cursor = checkpointInt(root["cursor"],0,dl.numBatches)
  let initial = checkpointInt(root["initial_step"],0,high(int))
  checkpointRequire(dl.epoch-1 <= (high(int)-initial) div dl.numBatches,
    "session epoch/step overflow")
  let previous = initial+(dl.epoch-1)*dl.numBatches
  checkpointRequire(dl.cursor <= high(int)-previous and
    previous+dl.cursor == stored.snapshot.optimizer.steps,"session/model step mismatch")
  let order = root["indices"]
  checkpointRequire(order.kind == JArray and order.len == rows,"permutation length")
  var visited = newSeq[bool](rows)
  for i in 0..<order.len:
    let node = order[i]
    let index = checkpointInt(node,0,rows-1)
    checkpointRequire(not visited[index],"duplicate permutation index")
    checkpointRequire(dl.shuffle or index == i,"noncanonical unshuffled order")
    visited[index] = true
    dl.indices[i] = index
  let rate = checkpointFloat(root["learning_rate"])
  sessionRate(rate)
  let seen = checkpointInt(root["seen"],0,rows)
  let expectedSeen = if dl.cursor == dl.numBatches: rows else: dl.cursor*size
  checkpointRequire(seen == expectedSeen,"session sample accounting mismatch")
  checkpointRequire(root["weighted_loss"].kind in {JInt,JFloat},"expected loss sum")
  let loss = root["weighted_loss"].getFloat()
  checkpointRequire(classify(loss) notin {fcNan,fcInf,fcNegInf} and loss >= 0 and
    (seen > 0 or loss == 0),"invalid session loss sum")
  result = OpenClSessionState(dataX:data.x,dataY:data.y,loader:dl,
    dataKey:data.key,initialStep:initial,rate:rate,seen:seen,weightedLoss:loss)

proc loadOpenClTrainingSession*(ctx: OpenClContext; path: string; x,y: Tensor;
    maxBytes=256*1024*1024; maxDataBytes=256*1024*1024): OpenClTrainingSession =
  ## Validate all CPU metadata/data first, then stage the complete device state.
  checkpointRequire(not ctx.isClosed,"context is nil or closed")
  let metadata = readSessionMeta(path,maxBytes)
  let stored = readTrainingCheckpoint(path / "model",maxBytes)
  let state = decodeSession(metadata,stored,x,y,maxDataBytes)
  state.model = OpenClModel(owner:ctx,widths:stored.widths,modelName:stored.name,
    layerNames:stored.layerNames)
  result = OpenClTrainingSession(state:state)
  state.model.engine = newOpenClMlpFromState(ctx,stored.snapshot)

proc restoreTrainingSessionCheckpoint*(s: OpenClTrainingSession; path: string;
    maxBytes=256*1024*1024; maxDataBytes=256*1024*1024) =
  ## Keep identity and context. Replace model, cursor, RNG, rate and partial
  ## epoch accounting together. Any recoverable failure preserves the old state.
  let state = liveSession(s)
  let candidate = loadOpenClTrainingSession(state.model.owner,path,
    state.dataX,state.dataY,maxBytes,maxDataBytes)
  try:
    checkpointRequire(candidate.state.model.widths == state.model.widths,
      "session architecture mismatch")
    checkpointRequire(optimizerConfig(candidate.state.model) == optimizerConfig(state.model),
      "session optimizer mismatch")
    s.state = candidate.state
    candidate.state = nil
    close(state.model)
  finally:
    close(candidate)
