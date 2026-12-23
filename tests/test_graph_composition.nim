## Lot 38: graph fragments, multi-head training, hybrid architecture checkpoints.
import std/[math,tables,os,tempfiles,json]
import nimml
import nimml/io/arch_desc

proc near(a,b:float64;tol=1e-5) =
  doAssert abs(a-b)<=tol*max(1.0,abs(b)), $a & " != " & $b
proc exact(a,b:Tensor) =
  doAssert a.shape==b.shape
  let aa=a.contiguous; let bb=b.contiguous
  for i in 0..<aa.numel:
    doAssert cast[uint32](aa.basePtr[i])==cast[uint32](bb.basePtr[i])
template rejects(body:untyped) =
  block:
    var rejected=false
    try: body
    except ValueError: rejected=true
    doAssert rejected

let proofDir=getEnv("OMNITEST_PROOF_DIR")
let proofDepth=getEnv("OMNITEST_PROOF_DEPTH")
let proofEnabled=proofDir.len>0 and proofDepth in ["2","3"]
var evidence:File
if proofEnabled:
  createDir(proofDir / "2")
  evidence=open(proofDir / "2" / "graph-observations.csv",fmWrite)
  evidence.writeLine("case,mode,metric,actual,expected")
  evidence.flushFile()
proc observed(name,mode,metric:string;actual,expected:float64) =
  if proofEnabled:
    evidence.writeLine(name,",",mode,",",metric,",",actual,",",expected)
    evidence.flushFile()

proc residualFragment(d:DenseLayer):CompiledGraph =
  let f=graph("residual")
  let x=f.input("features",[1,1])
  let h=f.node(d,x,"linear")
  discard f.output(f.add(h,x,"skip"),"residual")
  compile(f)

proc siameseGraph():Model =
  let shared=dense(1,1,"encoder")
  shared.W.fill(2); shared.b.fill(0)
  let fragment=residualFragment(shared)
  let g=graph("siamese")
  let a=g.input("a"); let b=g.input("b")
  let left=g.inlineGraph(fragment,toTable([("features",a)]),"left")
  let right=g.inlineGraph(fragment,toTable([("features",b)]),"right")
  # Duplicate namespace rejection must leave the parent usable.
  rejects: discard g.inlineGraph(fragment,toTable([("features",b)]),"right")
  discard g.output(left["residual"],"left_score")
  discard g.output(right["residual"],"right_score")
  build(g)

let inputs=toTable([("a",ones([1,1])),("b",full([1,1],3'f32))])
let targets=toTable([("right_score",zeros([1,1])),("left_score",zeros([1,1]))])
let objectives=toTable([("right_score",graphObjective(lossMSE(),0.25'f32)),
  ("left_score",graphObjective(lossMSE()))])

block namedTraining:
  for mode in [dmManual,dmAutograd]:
    let m=siameseGraph()
    doAssert m.layers.len==1 and m.uniqueParameters.len==2
    let opt=sgd(lr=0.01'f32)
    configure(m,opt,lossMSE(),diffMode=mode,prepareOptimizations=true,accumSteps=2)
    let d=DenseLayer(m.layers[0])
    let r=trainGraphStep(m,inputs,targets,objectives,opt,mode,doStep=false)
    near(r.totalLoss,29.25,0)
    near(r.headLosses["left_score"],9,0)
    near(r.headLosses["right_score"],81,0)
    near(d.pW.grad[0,0],19.5,0)
    near(d.pB.grad[0],10.5,0)
    let before=d.pW.grad[0,0]
    var badTargets=targets
    badTargets["right_score"]=zeros([1,2])
    rejects: discard trainGraphStep(m,inputs,badTargets,objectives,opt,mode,accumIndex=1)
    doAssert d.pW.grad[0,0]==before and opt.t==0
    discard trainGraphStep(m,inputs,targets,objectives,opt,mode,accumIndex=1)
    near(d.W[0,0],1.805)
    near(d.b[0], -0.105)
    doAssert d.pW.version==1 and opt.t==1
    observed("siamese",$mode,"loss",r.totalLoss,29.25)
    observed("siamese",$mode,"shared_gradient",before,19.5)
    observed("siamese",$mode,"shared_weight",d.W[0,0],1.805)
    observed("siamese",$mode,"bias",d.b[0], -0.105)
    observed("siamese",$mode,"optimizer_steps",float64(opt.t),1)

block shapeAndBackward:
  let m=siameseGraph()
  let outp=forward(m,inputs)
  var bad=toTable([("left_score",ones([1,1])),("right_score",ones([2,1]))])
  rejects: discard backward(m,bad)
  doAssert DenseLayer(m.layers[0]).pW.grad[0,0]==0
  bad["right_score"]=ones([1,1])
  discard backward(m,bad)
  rejects: discard backward(m,bad)
  discard forward(m,inputs)
  let badInputs=toTable([("a",ones([2,1])),("b",ones([1,1]))])
  rejects: discard forward(m,badInputs)
  rejects: discard backward(m,bad)
  doAssert outp["left_score"][0,0]==3
  # The constraints inherited from a fragment survive descriptor round trip.
  let rebuilt=rebuildFromDesc(architectureDesc(m))
  rejects: discard forward(rebuilt,badInputs)
  let g=graph("conflict")
  let x=g.input("x",[2,1])
  let f=residualFragment(dense(1,1))
  rejects: discard g.inlineGraph(f,toTable([("features",x)]),"bad")
  discard g.output(x)
  let unchanged=build(g)
  doAssert unchanged.layers.len==0 and forward(unchanged,ones([2,1])).shape== @[2,1]
  # Invalid edge port is rejected instead of silently rewritten as out.
  let desc=architectureDesc(m)
  let src=desc["nodes"][0]["inputs"][0][0].getStr()
  desc["nodes"][0]["inputs"] = %*[[src,"invalid"]]
  rejects: discard rebuildFromDesc(desc)
  observed("validation","manual","rollback_and_rejections",1,1)

proc hybridGraph():Model =
  let conv=conv2d(1,1,1,1,name="conv",kernel=ckDirect)
  conv.W.fill(2); conv.b.fill(0)
  let vision=graph("vision")
  let image=vision.input("image",[1,1,2,2])
  let v=vision.node(conv,image,"conv")
  discard vision.output(vision.node(flatten("vision_flat"),v,"flat"),"features")
  let seqBranch=graph("sequence")
  let tokens=seqBranch.input("sequence",[1,2,1])
  let linear=seqLinear(1,1,"sequence_projection")
  linear.params[0].fill(3); linear.params[1].fill(0)
  let z=seqBranch.node(linear,tokens,"project")
  discard seqBranch.output(seqBranch.node(flatten("sequence_flat"),z,"flat"),"features")
  let parent=graph("hybrid")
  let a=parent.input("image")
  let b=parent.input("sequence")
  let va=parent.inlineGraph(compile(vision),toTable([("image",a)]),"vision")
  let vb=parent.inlineGraph(compile(seqBranch),toTable([("sequence",b)]),"sequence")
  let features=parent.concat([va["features"],vb["features"]],1,"fusion")
  let head=dense(6,1,"head")
  head.W.fill(1); head.b.fill(0)
  discard parent.output(parent.node(head,features,"head"),"score")
  build(parent)

block hybrid:
  let x=toTable([("image",ones([1,1,2,2])),("sequence",ones([1,2,1]))])
  let y=toTable([("score",zeros([1,1]))])
  let objectives=toTable([("score",graphObjective(lossMSE()))])
  let a=hybridGraph(); let b=hybridGraph()
  let oa=sgd(lr=0.001'f32); let ob=sgd(lr=0.001'f32)
  let r=trainGraphStep(a,x,y,objectives,oa,dmManual)
  let s=trainGraphStep(b,x,y,objectives,ob,dmAutograd)
  near(r.totalLoss,196,0); near(s.totalLoss,196,0)
  for i,w in a.params:
    for j in 0..<w.numel: near(w.basePtr[j],b.params[i].basePtr[j])
  let dir=createTempDir("nimml-hybrid-","")
  try:
    let path=dir / "hybrid.safetensors"
    saveModel(a,path)
    let restored=loadModel(path)
    exact(forward(a,x)["score"],forward(restored,x)["score"])
    observed("hybrid","manual","loss",r.totalLoss,196)
    observed("hybrid","autograd","loss",s.totalLoss,196)
    observed("hybrid","checkpoint","prediction_exact",1,1)
  finally: removeDir(dir)

block distinctTiedCheckpoint:
  let a=dense(1,1,"a")
  let b=dense(1,1,"b")
  a.W.fill(2); a.b.fill(0); b.b.fill(1)
  tieDenseWeight(b,a)
  setParameterTrainable(a.pW,false)
  let g=graph("distinct_ties")
  let x=g.input("x",[1,1])
  let ha=g.node(a,x,"first")
  discard g.output(g.node(b,ha,"second"))
  let m=build(g)
  let dir=createTempDir("nimml-graph-tie-","")
  try:
    let path=dir / "tied.safetensors"
    saveModel(m,path)
    let restored=loadModel(path)
    let ra=DenseLayer(restored.layers[0]); let rb=DenseLayer(restored.layers[1])
    doAssert ra.pW==rb.pW and not ra.pW.trainable
    exact(forward(m,ones([1,1])),forward(restored,ones([1,1])))
    observed("tied_graph","checkpoint","restored_owner_and_freeze",1,1)
  finally: removeDir(dir)

if proofEnabled: evidence.close()
shutdownPool()
echo "graph composition PASS"
