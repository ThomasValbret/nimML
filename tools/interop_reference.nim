## Independent interoperability worker: inputs written by Python libraries,
## native evaluation only. No Python dependencies at NimML runtime.
import std/[os,json,tables]
import nimml

proc collectCached[C: LanguageCache|PagedLanguageCache](lm: LanguageModelLayer;
    ids: seq[int]; prefix, vocab: int; cache: C): Tensor =
  result = empty([1,ids.len,vocab])
  let startIds = tokenIds([1,prefix],ids[0..<prefix])
  let promptLogits = lm.cachedPrefill(startIds,cache).contiguous
  doAssert promptLogits.shape == @[1,prefix,vocab]
  copyMem(result.basePtr,promptLogits.basePtr,promptLogits.numel*sizeof(Scalar))
  for i in prefix..<ids.len:
    let stepIds = tokenIds([1,1],[ids[i]])
    let logits = lm.cachedStep(stepIds,cache).contiguous
    doAssert logits.shape == @[1,1,vocab]
    copyMem(offsetPtr(result.basePtr,i*vocab),logits.basePtr,vocab*sizeof(Scalar))

proc run(dir: string) =
  let cfg = parseFile(dir / "case.json")
  let task = cfg["task"].getStr()
  var outp = initTable[string,Tensor]()
  case task
  of "iris":
    let data = loadF32(dir / "inputs.safetensors")
    let knn = fitKNN(data["train_x"],data["train_y"],5)
    outp["knn"] = knnPredict(knn,data["test_x"],true)
    let imported = importOnnxFile(dir / "model.onnx")
    outp["onnx"] = predict(imported,data["test_x"])
  of "diabetes":
    let data = loadF32(dir / "inputs.safetensors")
    let model = fitLinearRegression(data["train_x"],data["train_y"],ridge=1'f32)
    outp["ridge"] = predictLinearRegression(model,data["test_x"])
    let path = dir / "ridge.nimml"
    saveClassicModel(model,path)
    outp["restored"] = predictLinearRegression(
      loadClassicModel(path,LinearRegression),data["test_x"])
  of "gpt2", "llama":
    let weights = dir / "model.safetensors"
    let config = dir / "config.json"
    let lm = if task == "gpt2": loadGpt2LanguageModel(config,weights)
             else: loadLlamaLanguageModel(config,weights)
    lm.training = false
    var ids: seq[int]
    for item in cfg["ids"]: ids.add(item.getInt())
    let prefix = cfg["prefix"].getInt()
    let vocab = cfg["vocab"].getInt()
    doAssert prefix > 0 and prefix < ids.len
    outp["full"] = lm.forwardMasked(tokenIds([1,ids.len],ids),@[])
    doAssert outp["full"].shape == @[1,ids.len,vocab]
    outp["contiguous"] = collectCached(lm,ids,prefix,vocab,
                                         newLanguageCache(lm,1,ids.len))
    outp["paged"] = collectCached(lm,ids,prefix,vocab,
                                     newPagedLanguageCache(lm,1,ids.len,pageSize=4))
  else:
    raise newException(ValueError,"unknown interop task: " & task)
  saveF32(dir / "observations.safetensors",outp)

doAssert paramCount() == 1
let ctx = newExecutionContext(threads=1,backend=backendAuto,deterministic=true,seed=42)
try:
  withContext(ctx): run(paramStr(1))
finally:
  shutdown(ctx)
shutdownPool()
echo "interop worker: OK"
