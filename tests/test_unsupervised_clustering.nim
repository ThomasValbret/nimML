import std/[math,unittest]
import nimml
import nimml/classic/persist_codec

proc matrix(n,d:int;xs:openArray[float32]):Tensor =
  result=empty([n,d])
  doAssert xs.len==result.numel
  for i,v in xs: result.basePtr[i]=v
proc near(a,b:float64):bool = abs(a-b)<1e-10

suite "Unsupervised clustering":
  test "DBSCAN density, self-neighbors, all noise, ownership and extension":
    let x=matrix(7,1,[0'f32,0.25,0.5,4,4.25,4.5,10])
    let m=fitDBSCAN(x,0.25,2)
    check m.labels== @[0,0,0,1,1,1,-1]
    check m.coreIndices== @[0,1,2,3,4,5]
    check m.clusterCount==2
    let restored=decodeClassicModel(encodeClassicModel(m),DBSCAN)
    check restored.labels==m.labels
    check restored.predictDBSCAN(matrix(4,1,[0.125'f32,4.7,2,10]))== @[0,1,-1,-1]
    var ids=m.labels
    ids[0]=99
    check m.labels[0]==0
    x.basePtr[0]=999
    check m.predictDBSCAN(matrix(1,1,[0'f32]))== @[0]
    let noise=fitDBSCAN(x,0.1,100)
    check noise.clusterCount==0
    check noise.coreIndices.len==0
    check decodeClassicModel(encodeClassicModel(noise),DBSCAN).predictDBSCAN(x)== @[-1,-1,-1,-1,-1,-1,-1]
    check m.predictDBSCAN(empty([0,1])).len==0
    check fitDBSCAN(matrix(1,1,[9'f32]),1,1).labels== @[0]
  test "distance stability, strided input, deterministic border policy":
    let x=matrix(4,1,[1e8'f32,1e8'f32+8,1e8'f32+32,1e8'f32+40])
    check fitDBSCAN(x,9,2).labels== @[0,0,1,1]
    let st=matrix(2,4,[0'f32,0.25,4,4.25,0,0,1,1]).transpose
    check fitDBSCAN(st,0.3,2).labels== @[0,0,1,1]
    # Two four-core blobs with a shared non-core border (three neighbors).
    let border=matrix(9,1,[-1'f32,-1.5,-1.5,-1.5,1,1.5,1.5,1.5,0])
    let m=fitDBSCAN(border,1,4)
    check m.labels== @[0,0,0,0,1,1,1,1,0]
    check m.coreIndices== @[0,1,2,3,4,5,6,7]
    check m.predictDBSCAN(matrix(1,1,[0'f32]))== @[0]
  test "hierarchy distances, cuts, persistence and monotonicity":
    let x=matrix(4,1,[0'f32,1,5,7])
    for lk in [linkageSingle,linkageComplete,linkageAverage,linkageWard]:
      let m=fitAgglomerative(x,lk)
      check m.cutTree(4)== @[0,1,2,3]
      check m.cutTree(2)== @[0,0,1,1]
      check m.cutTree(1)== @[0,0,0,0]
      check m.cutDistance(1)== @[0,0,1,2]
      check m.merges.len==3
      check near(m.merges[0].distance,1)
      check near(m.merges[1].distance,2)
      let last=case lk
        of linkageSingle: 4.0
        of linkageComplete: 7.0
        of linkageAverage: 5.5
        of linkageWard: sqrt(60.5)
      check near(m.merges[2].distance,last)
      let saved=decodeClassicModel(encodeClassicModel(m),Agglomerative)
      check saved.merges==m.merges
      check saved.linkage==lk
      check saved.cutTree(2)==m.cutTree(2)
    let tied=fitAgglomerative(matrix(4,1,[1'f32,1,1,1]))
    check tied.merges[0].left==0 and tied.merges[0].right==1
    check tied.cutDistance(0)== @[0,0,0,0]
    check fitAgglomerative(matrix(1,1,[1'f32])).cutTree(1)== @[0]
  test "internal and sparse external metrics":
    let x=matrix(4,1,[0'f32,1,4,5])
    let labs= @[100,100,-7,-7]
    let s=silhouetteReport(x,labs)
    check near(s.mean,(1-1/4.5+1-1/3.5)/2)
    check near(daviesBouldinScore(x,labs),0.25)
    check near(adjustedRandIndex(labs,[-5,-5,9,9]),1)
    check near(adjustedRandIndex(labs,[0,1,0,1]), -0.5)
    check near(normalizedMutualInfo(labs,[-5,-5,9,9]),1)
    check near(normalizedMutualInfo(labs,[0,1,0,1]),0)
    check near(adjustedRandIndex([0],[999]),1)
    check normalizedMutualInfo([1,1],[0,1])==0
    check silhouetteReport(x,[0,0,1,-1],true).indices== @[0,1,2]
    check silhouetteReport(x,[0,0,1,-1],true).values[2]==0
    let wide=matrix(4,1,[1e8'f32,1e8'f32+8,1e8'f32+32,1e8'f32+40])
    check near(daviesBouldinScore(wide,labs),0.25)
    check daviesBouldinScore(matrix(3,1,[0'f32,0,0]),[0,0,1])==0
  test "budget, invalid input and malformed artifacts":
    let x=matrix(3,1,[0'f32,0,1])
    expect ValueError: discard fitDBSCAN(x,0,2)
    expect ValueError: discard fitDBSCAN(x,1,0)
    expect ValueError: discard fitDBSCAN(x,1,2,maxDistancePairs=17)
    expect ValueError: discard fitAgglomerative(x,maxDistanceBytes=23)
    expect ValueError: discard fitAgglomerative(x,maxSamples=2)
    expect ValueError: discard silhouetteScore(x,[0,0,0])
    expect ValueError: discard silhouetteScore(x,[0,1,2])
    expect ValueError: discard silhouetteScore(x,[0,0,1],maxDistancePairs=8)
    expect ValueError: discard daviesBouldinScore(matrix(3,1,[-1'f32,1,0]),[0,0,1])
    expect ValueError: discard adjustedRandIndex([0,1],[2])
    expect ValueError: discard fitAgglomerative(x).cutTree(0)
    expect ValueError: discard fitDBSCAN(matrix(1,1,[NaN.float32]),1)
    expect ValueError: discard fitDBSCAN(x,1,2).predictDBSCAN(matrix(1,2,[0'f32,0]))
    expect ClassicFormatError: discard encodeClassicModel(default(DBSCAN))
    expect ClassicFormatError: discard encodeClassicModel(default(Agglomerative))
    var w=beginClassicWrite(cmAgglomerative,classicLimits())
    w.putInt(2); w.putU32(0); w.putCount(1)
    w.putInt(0); w.putInt(2); w.putInt(2); w.putF64(1)
    expect ClassicFormatError: discard decodeClassicModel(finishClassicWrite(move(w)),Agglomerative)
  test "parallel paths preserve results":
    let x=empty([480,2])
    var labs=newSeq[int](480)
    for i in 0..<480:
      labs[i]=i div 160
      x.basePtr[2*i]=float32(labs[i]*10)+float32(i mod 16)/20
      x.basePtr[2*i+1]=float32((i div 16) mod 10)/20
    let one=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
    let four=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
    var a:DBSCAN; var s:SilhouetteReport; var h:Agglomerative
    withContext(one):
      a=fitDBSCAN(x,0.2,3)
      s=silhouetteReport(x,labs)
      h=fitAgglomerative(x,linkageAverage)
    withContext(four):
      let b=fitDBSCAN(x,0.2,3)
      check a.labels==b.labels
      check a.predictDBSCAN(x)==b.predictDBSCAN(x)
      check s.values==silhouetteReport(x,labs).values
      check h.merges==fitAgglomerative(x,linkageAverage).merges
      check adjustedRandIndex(b.labels,labs)==1
    shutdown(one); shutdown(four)
