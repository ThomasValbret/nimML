## Actual OpenCL end-to-end decoder qualification, independent FP64 oracle.
import std/[math,os,json]
import nimml/core/tensor
import nimml/gpu

template rejected(body: untyped) =
  block:
    var failed=false
    try: body
    except OpenClError: failed=true
    doAssert failed

proc fixture(shape: openArray[int]; salt=0; scale=0.125'f32): Tensor =
  result=empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i]=float32((i*7+salt) mod 29-14)*scale/16'f32

proc makeWeights(c: OpenClDecoderConfig; depth: int): OpenClDecoderWeights =
  let d=c.modelDim
  let k=c.kvHeads*(d div c.queryHeads)
  let f=c.hiddenDim
  result.embedding=fixture([c.vocabSize,d],1,1'f32)
  result.finalNorm=ones([d])
  result.lmHead=fixture([d,c.vocabSize],3,0.5'f32)
  for i in 0..<d: result.finalNorm.basePtr[i]+=float32(i mod 5-2)/32'f32
  for i in 0..<depth:
    var l=OpenClDecoderLayerWeights(norm1:ones([d]),norm2:ones([d]),
      wq:fixture([d,d],i*3+1),wk:fixture([d,k],i*3+2),
      wv:fixture([d,k],i*3+3),wo:fixture([d,d],i*3+4),
      gate:fixture([d,f],i*3+5),up:fixture([d,f],i*3+6),
      down:fixture([f,d],i*3+7))
    for j in 0..<d:
      l.norm1.basePtr[j]+=float32((j+i) mod 5-2)/16'f32
      l.norm2.basePtr[j]+=float32((j+i+1) mod 7-3)/32'f32
    result.layers.add(l)

proc idsFixture(batch,tokens,vocab: int; salt=0): Tensor =
  result=empty([batch,tokens])
  for i in 0..<result.numel: result.basePtr[i]=float32((i*3+salt) mod vocab)

proc exact(a,b: Tensor) =
  doAssert a.shape==b.shape
  let ac=a.contiguous
  let bc=b.contiguous
  for i in 0..<a.numel:
    doAssert cast[uint32](ac.basePtr[i])==cast[uint32](bc.basePtr[i]), $i

proc values(t: Tensor): seq[float64] =
  let c=t.contiguous
  result=newSeq[float64](c.numel)
  for i in 0..<c.numel: result[i]=float64(c.basePtr[i])

proc check(t: Tensor; expected: seq[float64]; atol=5e-5; rtol=5e-4) =
  let a=values(t)
  doAssert a.len==expected.len
  for i in 0..<a.len:
    doAssert classify(a[i]) notin {fcNan,fcInf,fcNegInf}
    doAssert abs(a[i]-expected[i])<=atol+rtol*abs(expected[i]),
      "coefficient " & $i & ": " & $a[i] & " vs " & $expected[i]

proc referenceLinear(x: seq[float64]; w: Tensor): seq[float64] =
  let (n,m)=(w.shape[0],w.shape[1])
  let rows=x.len div n
  let weights=values(w)
  result=newSeq[float64](rows*m)
  for i in 0..<rows:
    for j in 0..<m:
      for k in 0..<n: result[i*m+j]+=x[i*n+k]*weights[k*m+j]

proc referenceNorm(x: seq[float64]; weight: Tensor; eps: float64): seq[float64] =
  let s=values(weight)
  let d=s.len
  result=newSeq[float64](x.len)
  for i in 0..<(x.len div d):
    var sum=0.0
    for j in 0..<d: sum+=x[i*d+j]*x[i*d+j]
    let inv=1.0/sqrt(sum/float64(d)+eps)
    for j in 0..<d: result[i*d+j]=x[i*d+j]*inv*s[j]

proc referenceRope(x: var seq[float64]; batch,tokens,heads,hd: int; base: float64) =
  let halfdim=hd div 2
  for b in 0..<batch:
    for t in 0..<tokens:
      for h in 0..<heads:
        let offset=((b*tokens+t)*heads+h)*hd
        for j in 0..<halfdim:
          let angle=float64(t)/pow(base,2.0*float64(j)/float64(hd))
          let u=x[offset+j]
          let v=x[offset+j+halfdim]
          x[offset+j]=u*cos(angle)-v*sin(angle)
          x[offset+j+halfdim]=u*sin(angle)+v*cos(angle)

proc headMajor(x: seq[float64]; batch,heads,tokens,hd: int): seq[float64] =
  result=newSeq[float64](x.len)
  for b in 0..<batch:
    for h in 0..<heads:
      for t in 0..<tokens:
        for j in 0..<hd:
          result[((b*heads+h)*tokens+t)*hd+j]=x[((b*tokens+t)*heads+h)*hd+j]

type OracleResult = object
  logits: seq[float64]
  keys,vals: seq[seq[float64]]

proc oracle(c: OpenClDecoderConfig; w: OpenClDecoderWeights; ids: Tensor): OracleResult =
  let (batch,tokens)=(ids.shape[0],ids.shape[1])
  let d=c.modelDim
  let hd=d div c.queryHeads
  let hq=c.queryHeads
  let hkv=c.kvHeads
  let emb=values(w.embedding)
  let tokenValues=values(ids)
  var x=newSeq[float64](batch*tokens*d)
  for row in 0..<tokenValues.len:
    let id=int(tokenValues[row])
    for j in 0..<d: x[row*d+j]=emb[id*d+j]
  for l in w.layers:
    let a=referenceNorm(x,l.norm1,float64(c.epsilon))
    var q=referenceLinear(a,l.wq)
    var k=referenceLinear(a,l.wk)
    let v=referenceLinear(a,l.wv)
    referenceRope(q,batch,tokens,hq,hd,c.ropeBase)
    referenceRope(k,batch,tokens,hkv,hd,c.ropeBase)
    result.keys.add(headMajor(k,batch,hkv,tokens,hd))
    result.vals.add(headMajor(v,batch,hkv,tokens,hd))
    var attention=newSeq[float64](x.len)
    for b in 0..<batch:
      for t in 0..<tokens:
        for h in 0..<hq:
          let group=h div (hq div hkv)
          let qi=((b*tokens+t)*hq+h)*hd
          var scores=newSeq[float64](t+1)
          var maximum=NegInf
          for j in 0..t:
            let ki=((b*tokens+j)*hkv+group)*hd
            for f in 0..<hd: scores[j]+=q[qi+f]*k[ki+f]
            scores[j]/=sqrt(float64(hd))
            maximum=max(maximum,scores[j])
          var den=0.0
          for j in 0..t:
            scores[j]=exp(scores[j]-maximum)
            den+=scores[j]
          for j in 0..t:
            let vi=((b*tokens+j)*hkv+group)*hd
            for f in 0..<hd: attention[qi+f]+=scores[j]/den*v[vi+f]
    let proj=referenceLinear(attention,l.wo)
    for i in 0..<x.len: x[i]+=proj[i]
    let n=referenceNorm(x,l.norm2,float64(c.epsilon))
    let g=referenceLinear(n,l.gate)
    var u=referenceLinear(n,l.up)
    for i in 0..<u.len:
      u[i]*=g[i]/(1.0+exp(-g[i]))
    let down=referenceLinear(u,l.down)
    for i in 0..<x.len: x[i]+=down[i]
  result.logits=referenceLinear(referenceNorm(x,w.finalNorm,float64(c.epsilon)),w.lmHead)

proc embedHost(w: OpenClDecoderWeights; ids: Tensor): Tensor =
  let d=w.embedding.shape[1]
  result=empty([ids.shape[0],ids.shape[1],d])
  let ic=ids.contiguous
  let e=w.embedding.contiguous
  for i in 0..<ids.numel:
    for j in 0..<d: result.basePtr[i*d+j]=e.basePtr[int(ic.basePtr[i])*d+j]

let selection=getEnv("NIMML_OPENCL_TEST_DEVICE","gpu")
doAssert selection in ["cpu","gpu"]
let kind=if selection=="cpu": oclCpuTest else: oclGpu
let ctx=newProfiledOpenClContext(deviceKind=kind,memoryLimit=32*1024*1024)
let info=ctx.deviceInfo
doAssert info.isGpu==(kind==oclGpu)
var cases=0
let profiles=newJArray()

proc testModel(c: OpenClDecoderConfig; batch,depth: int; chunks: seq[int]; cacheOn: bool) =
  var tokens=0
  for t in chunks: tokens+=t
  let w=makeWeights(c,depth)
  let ids=idsFixture(batch,tokens,c.vocabSize,2)
  let reference=oracle(c,w,ids)
  let m=newOpenClDecoder(ctx,c,w)
  let storage=deviceBytes(ctx)
  resetProfile(ctx)
  let s=newOpenClDecoderSession(m,batch,c.maxPositions)
  let creation=profileSnapshot(ctx)
  let capacityBytes=8*batch*c.kvHeads*c.maxPositions*(c.modelDim div c.queryHeads)*depth
  doAssert creation.uploads.commands==0 and creation.downloads.commands==0
  doAssert creation.kernels.commands==0
  doAssert creation.allocations==uint64(2*depth)
  doAssert creation.allocatedBytes==uint64(capacityBytes)
  doAssert deviceBytes(ctx)==storage+capacityBytes
  let twin=newOpenClDecoderSession(m,batch,c.maxPositions)
  let xd=toDevice(ctx,ids)
  let embeddings=toDevice(ctx,embedHost(w,ids))
  var full,other: OpenClTensor
  try:
    doAssert decoderConfig(m)==c and decoderLayerCount(m)==depth
    doAssert decoderLength(s)==0 and decoderCapacity(s)==c.maxPositions
    doAssert decoderLength(twin)==0
    resetProfile(ctx)
    full=predict(m,xd)
    let p=profileSnapshot(ctx)
    doAssert p.timingsComplete and p.uploads.commands==0
    doAssert p.downloads.bytes==4*p.downloads.commands
    doAssert full.shape == @[batch,tokens,c.vocabSize]
    let expected=toCpu(full)
    check(expected,reference.logits)
    check(predict(m,ids),reference.logits)
    other=predictEmbeddings(m,embeddings)
    exact(toCpu(other),expected)
    close(other)
    # Source tensors may be mutated after construction; private model is unchanged.
    let old=w.lmHead.basePtr[0]
    w.lmHead.basePtr[0]=old+10'f32
    other=predict(m,xd)
    exact(toCpu(other),expected)
    close(other)
    w.lmHead.basePtr[0]=old
    var offset=0
    var singleBytes:uint64
    for length in chunks:
      let chunk=toDevice(ctx,ids.slice(1,offset,offset+length))
      let before=deviceBytes(ctx)
      resetProfile(ctx)
      let y=decode(s,chunk)
      let p=profileSnapshot(ctx)
      doAssert p.timingsComplete and p.uploads.commands==0
      doAssert p.downloads.commands>0 and p.downloads.bytes==4*p.downloads.commands
      doAssert p.liveBytes==uint64(before+4*y.numel)
      doAssert decoderLength(s)==offset+length and decoderLength(twin)==0
      exact(toCpu(y),expected.slice(1,offset,offset+length))
      if length==1:
        if singleBytes==0: singleBytes=p.allocatedBytes
        else: doAssert singleBytes==p.allocatedBytes
        profiles.add(%*{"batch":batch,"query_heads":c.queryHeads,"kv_heads":c.kvHeads,
          "depth":depth,"prefix":offset+1,"cache_on":cacheOn,"kernel_commands":p.kernels.commands,
          "scalar_bytes":p.downloads.bytes,"uploads":p.uploads.commands,
          "logical_allocations":p.allocations,"allocated_bytes":p.allocatedBytes})
      close(y); close(chunk)
      offset+=length
    # Compare complete K/V contents, not merely logits.
    for i in 0..<depth:
      let prefix=decoderCacheSnapshot(s,i)
      doAssert prefix.key.shape == @[batch,c.kvHeads,tokens,c.modelDim div c.queryHeads]
      check(toCpu(prefix.key),reference.keys[i])
      check(toCpu(prefix.value),reference.vals[i])
      close(prefix.key); close(prefix.value)
      let emptyPrefix=decoderCacheSnapshot(twin,i)
      doAssert emptyPrefix.key.shape[2]==0 and emptyPrefix.value.shape[2]==0
      close(emptyPrefix.key); close(emptyPrefix.value)
    # Independent sessions can use shared immutable weights.
    other=decodeEmbeddings(twin,embeddings)
    exact(toCpu(other),expected)
    close(other)
    let saved=decoderCacheSnapshot(s,0)
    resetDecoderSession(s)
    doAssert decoderLength(s)==0 and decoderLength(twin)==tokens
    other=decode(s,xd)
    exact(toCpu(other),expected)
    close(other)
    let current=decoderCacheSnapshot(s,0)
    exact(toCpu(saved.key),toCpu(current.key))
    exact(toCpu(saved.value),toCpu(current.value))
    close(saved.key); close(saved.value); close(current.key); close(current.value)
    exact(toCpu(xd),ids)
  finally:
    for t in [full,other,xd,embeddings]: close(t)
    close(twin); close(s); close(m)
  doAssert deviceBytes(ctx)==0
  inc cases

try:
  for cacheOn in [false,true]:
    setBufferCacheLimit(ctx,if cacheOn: 2*1024*1024 else: 0)
    testModel(openClDecoderConfig(8,2,2,11,13,7),1,1,@[7],cacheOn)
    testModel(openClDecoderConfig(16,4,2,13,17,9),2,3,@[2,1,2,1,1],cacheOn)
    testModel(openClDecoderConfig(12,3,1,9,11,6),1,2,@[1,1,1,1,1,1],cacheOn)
    # Both layout axes can be singleton, with multiple batches and chunks.
    testModel(openClDecoderConfig(4,1,1,7,9,5),2,2,@[2,1,2],cacheOn)
    # Exercise exactly 7/8/9 rows around the small-row dispatch boundary
    # (non-multiple-of-eight inner and hidden widths). Also B=2,T=3/4.
    testModel(openClDecoderConfig(18,3,1,13,19,26),1,2,@[7,1,8,1,9],cacheOn)
    testModel(openClDecoderConfig(16,4,2,13,19,8),2,2,@[3,4,1],cacheOn)
    # Lot 111: all three small-row vector projection paths, mixed batch
    # and chunk sizes, prefill/decode transitions, GQA/MQA/MHA.
    testModel(openClDecoderConfig(64,4,2,32,36,12),2,2,@[1,3,4,1,1],cacheOn)
    testModel(openClDecoderConfig(48,3,1,28,40,9),1,2,@[7,1,1],cacheOn)
    testModel(openClDecoderConfig(32,2,2,24,28,10),1,2,@[8,1,1],cacheOn)
    # Lot 118: 7/8-row boundary and prefill score limit crossing.
    # A full 521-token forward uses the old path; chunks reach exactly
    # 512 and then exceed it with an eight-token fragment.
    testModel(openClDecoderConfig(8,2,1,11,13,521),1,1,@[7,8,113,384,8,1],cacheOn)
    # Aligned output blocks and unaligned chunks exercise GEMM8/GEMM4
    # switching in one model, including padding of an odd inner width.
    testModel(openClDecoderConfig(32,2,1,33,40,41),1,2,@[16,17,8],cacheOn)
    testModel(openClDecoderConfig(64,4,2,48,72,17),2,2,@[8,1,8],cacheOn)
    # Lot 120: aligned and tail feature vectors, causal key tails,
    # GQA/MQA/MHA and both sides of the prefill dispatch cutoff.
    testModel(openClDecoderConfig(20,2,1,25,29,25),1,2,@[8,7,9,1],cacheOn)
    testModel(openClDecoderConfig(56,4,4,35,43,13),2,2,@[4,3,5,1],cacheOn)
    if cacheOn: doAssert bufferCacheSnapshot(ctx).reuses>0
    trimBufferCache(ctx)
    doAssert bufferCacheSnapshot(ctx).reservedBytes==0
  setBufferCacheLimit(ctx,0)

  block kernelCacheInterleave:
    # Two distinct live models share a context. Interleave different
    # geometries/weights and sessions, reusing native kernel handles.
    let c1=openClDecoderConfig(8,2,1,11,13,4)
    let c2=openClDecoderConfig(32,2,2,24,28,6)
    let w1=makeWeights(c1,2)
    let w2=makeWeights(c2,2)
    let ids1=idsFixture(1,2,c1.vocabSize,1)
    let ids2=idsFixture(2,3,c2.vocabSize,3)
    let before=decoderKernelCacheSnapshot(ctx)
    let m1=newOpenClDecoder(ctx,c1,w1)
    let m2=newOpenClDecoder(ctx,c2,w2)
    let constructed=decoderKernelCacheSnapshot(ctx)
    doAssert constructed.creates==before.creates
    let s1=newOpenClDecoderSession(m1,1,4)
    let s2=newOpenClDecoderSession(m2,2,6)
    let x1=toDevice(ctx,ids1)
    let x2=toDevice(ctx,ids2)
    try:
      let expected1=predict(m1,ids1)
      let expected2=predict(m2,ids2)
      check(expected1,oracle(c1,w1,ids1).logits)
      check(expected2,oracle(c2,w2,ids2).logits)
      var warmed: OpenClDecoderKernelCacheStats
      for round in 0..<4:
        resetDecoderSession(s1); resetDecoderSession(s2)
        let y1=decode(s1,x1)
        let y2=decode(s2,x2)
        exact(toCpu(y1),expected1); exact(toCpu(y2),expected2)
        let t1=greedyNextTokens(y1)
        let t2=greedyNextTokens(y2)
        for t in [t1,t2,y1,y2]: close(t)
        doAssert decoderLength(s1)==2 and decoderLength(s2)==3
        let now=decoderKernelCacheSnapshot(ctx)
        doAssert not now.blocked and not now.countersSaturated
        doAssert now.creationFailures==0 and now.releaseErrors==0
        if kind==oclCpuTest:
          doAssert now.enabled and now.entries in 1'u64..17'u64
          if round==0: warmed=now
          else:
            doAssert now.creates==warmed.creates and now.createCalls==warmed.createCalls
            doAssert now.entries==warmed.entries and now.hits>warmed.hits
            doAssert now.releaseCalls==warmed.releaseCalls
        else:
          doAssert not now.enabled and now.entries==0 and now.creates==0 and now.hits==0
    finally:
      close(x1); close(x2); close(s1); close(s2); close(m1); close(m2)
    doAssert deviceBytes(ctx)==0
    inc cases

  block directValidationBoundary:
    # Same model except vocabulary width. Exactly one validation group
    # crosses 4096; every other boundary and command count is unchanged.
    for cacheOn in [false,true]:
      setBufferCacheLimit(ctx,if cacheOn: 2*1024*1024 else: 0)
      var kernelCounts,allocCounts,scalarCounts: seq[uint64]
      for vocab in [4095,4096,4097]:
        let c=openClDecoderConfig(8,2,1,11,vocab,4)
        let w=makeWeights(c,1)
        let ids=idsFixture(1,1,vocab,2)
        let m=newOpenClDecoder(ctx,c,w)
        let s=newOpenClDecoderSession(m,1,4)
        let x=toDevice(ctx,ids)
        try:
          resetProfile(ctx)
          let y=decode(s,x)
          let p=profileSnapshot(ctx)
          kernelCounts.add(p.kernels.commands)
          allocCounts.add(p.allocations)
          scalarCounts.add(p.downloads.commands)
          doAssert p.timingsComplete and p.uploads.commands==0
          doAssert p.downloads.bytes==4*p.downloads.commands
          check(toCpu(y),oracle(c,w,ids).logits)
          close(y)
          doAssert decoderLength(s)==1
        finally:
          close(x); close(s); close(m)
        doAssert deviceBytes(ctx)==0
        inc cases
      doAssert scalarCounts[0]==scalarCounts[1] and scalarCounts[1]==scalarCounts[2]
      doAssert kernelCounts[0]==kernelCounts[1] and allocCounts[0]==allocCounts[1]
      if kind==oclCpuTest:
        doAssert kernelCounts[2]==kernelCounts[1]+1
        doAssert allocCounts[2]==allocCounts[1]+1
      else:
        doAssert kernelCounts[2]==kernelCounts[1] and allocCounts[2]==allocCounts[1]
      trimBufferCache(ctx)
      doAssert bufferCacheSnapshot(ctx).reservedBytes==0
    setBufferCacheLimit(ctx,0)

  block lateLogitFailure:
    # Two layers stage real KV writes. Residual identity guarantees that
    # only the final projection overflows on an all-ones input.
    let c=openClDecoderConfig(4,2,1,3,3,4)
    var w=makeWeights(c,2)
    w.finalNorm=ones([4])
    w.lmHead=full([4,3],3e38'f32)
    for i in 0..<w.layers.len:
      w.layers[i].wo=zeros([4,4])
      w.layers[i].down=zeros([3,4])
    let m=newOpenClDecoder(ctx,c,w)
    let s=newOpenClDecoderSession(m,1,4)
    let twin=newOpenClDecoderSession(m,1,4)
    let good=toDevice(ctx,zeros([1,1,4]))
    let bad=toDevice(ctx,ones([1,1,4]))
    let a=decodeEmbeddings(s,good)
    let b=decodeEmbeddings(twin,good)
    close(a); close(b)
    var beforeKeys,beforeVals: seq[Tensor]
    for i in 0..<2:
      let snapshot=decoderCacheSnapshot(s,i)
      beforeKeys.add(toCpu(snapshot.key)); beforeVals.add(toCpu(snapshot.value))
      close(snapshot.key); close(snapshot.value)
    let before=deviceBytes(ctx)
    var numerical=false
    try: close(decodeEmbeddings(s,bad))
    except OpenClNumericalError: numerical=true
    doAssert numerical and decoderLength(s)==1 and deviceBytes(ctx)==before
    for i in 0..<2:
      let snapshot=decoderCacheSnapshot(s,i)
      exact(toCpu(snapshot.key),beforeKeys[i]); exact(toCpu(snapshot.value),beforeVals[i])
      close(snapshot.key); close(snapshot.value)
    let recovered=decodeEmbeddings(s,good)
    let expected=decodeEmbeddings(twin,good)
    exact(toCpu(recovered),toCpu(expected))
    doAssert decoderLength(s)==2 and decoderLength(twin)==2
    for i in 0..<2:
      let x=decoderCacheSnapshot(s,i)
      let y=decoderCacheSnapshot(twin,i)
      exact(toCpu(x.key),toCpu(y.key)); exact(toCpu(x.value),toCpu(y.value))
      for t in [x.key,x.value,y.key,y.value]: close(t)
    for t in [recovered,expected,good,bad]: close(t)
    close(s); close(twin); close(m)
    doAssert deviceBytes(ctx)==0
    inc cases

  block deferredValidationRollback:
    # First layer stages its suffix. Force nonfinites in the second layer
    # at boundaries whose validation is grouped/moved by lot 107.
    # A zero prefill is safe even with the huge (finite) weights.
    for cacheOn in [false,true]:
      setBufferCacheLimit(ctx,if cacheOn: 1024*1024 else: 0)
      for fault in ["norm1","qkv","key","value","rope","projected","norm2","gate","up","down"]:
        let c=openClDecoderConfig(4,2,1,3,3,4)
        var w=makeWeights(c,2)
        for i in 0..<2:
          w.layers[i].norm1=ones([4])
          w.layers[i].norm2=ones([4])
          w.layers[i].wq=zeros([4,4])
          w.layers[i].wk=zeros([4,2])
          w.layers[i].wv=zeros([4,2])
          w.layers[i].wo=zeros([4,4])
          w.layers[i].gate=zeros([4,3])
          w.layers[i].up=zeros([4,3])
          w.layers[i].down=zeros([3,4])
        # Make the first layer's newly staged keys/values nonzero for
        # nonzero inputs, while its residual stays an identity.
        w.layers[0].wk=full([4,2],0.125'f32)
        w.layers[0].wv=full([4,2],0.25'f32)
        let badHost=ones([1,1,4])
        case fault
        of "norm1":
          w.layers[1].norm1=full([4],3e38'f32)
          for j in 1..<4: badHost.basePtr[j]=0
        of "qkv":
          w.layers[1].wq=full([4,4],3e38'f32)
        of "key":
          w.layers[1].wk=full([4,2],3e38'f32)
        of "value":
          w.layers[1].wv=full([4,2],3e38'f32)
        of "rope":
          # At position one, Q is finite before rotation; cos(1)+sin(1)
          # makes the second component overflow. K/V remain zero.
          for j in 0..<4: w.layers[1].wq.basePtr[j*4+j]=3e38'f32
        of "projected":
          w.layers[1].wv=full([4,2],0.25'f32)
          w.layers[1].wo=full([4,4],3e38'f32)
        of "norm2":
          w.layers[1].norm2=full([4],3e38'f32)
          for j in 1..<4: badHost.basePtr[j]=0
        of "gate":
          w.layers[1].gate=full([4,3], -3e38'f32)
        of "up":
          # Gate is zero: an unguarded fused activation could conceal an
          # invalid up projection. The explicit operand check must reject.
          w.layers[1].up=full([4,3],3e38'f32)
        of "down":
          w.layers[1].gate=ones([4,3])
          w.layers[1].up=ones([4,3])
          w.layers[1].down=full([3,4],3e38'f32)
        else: doAssert false
        let m=newOpenClDecoder(ctx,c,w)
        let s=newOpenClDecoderSession(m,1,4)
        let twin=newOpenClDecoderSession(m,1,4)
        let good=toDevice(ctx,zeros([1,1,4]))
        let bad=toDevice(ctx,badHost)
        close(decodeEmbeddings(s,good))
        close(decodeEmbeddings(twin,good))
        var keys,vals: seq[Tensor]
        for i in 0..<2:
          let prefix=decoderCacheSnapshot(s,i)
          keys.add(toCpu(prefix.key)); vals.add(toCpu(prefix.value))
          close(prefix.key); close(prefix.value)
        let before=deviceBytes(ctx)
        var failed=false
        try: close(decodeEmbeddings(s,bad))
        except OpenClNumericalError: failed=true
        doAssert failed,"Expected overflow rejection at " & fault
        doAssert decoderLength(s)==1 and deviceBytes(ctx)==before
        for i in 0..<2:
          let prefix=decoderCacheSnapshot(s,i)
          exact(toCpu(prefix.key),keys[i]); exact(toCpu(prefix.value),vals[i])
          close(prefix.key); close(prefix.value)
        let recovered=decodeEmbeddings(s,good)
        let expected=decodeEmbeddings(twin,good)
        exact(toCpu(recovered),toCpu(expected))
        doAssert decoderLength(s)==2
        for i in 0..<2:
          let a=decoderCacheSnapshot(s,i)
          let b=decoderCacheSnapshot(twin,i)
          exact(toCpu(a.key),toCpu(b.key)); exact(toCpu(a.value),toCpu(b.value))
          for t in [a.key,a.value,b.key,b.value]: close(t)
        exact(toCpu(bad),badHost)
        for t in [recovered,expected,good,bad]: close(t)
        close(s); close(twin); close(m)
        doAssert deviceBytes(ctx)==0
        inc cases
      trimBufferCache(ctx)
      doAssert bufferCacheSnapshot(ctx).reservedBytes==0
    setBufferCacheLimit(ctx,0)

  block vectorProjectionRollback:
    # Aligned headDim=8 and hidden=12 select vector kernels on CPU OpenCL.
    # First layer stages a suffix before second-layer projection rejection.
    # A zero prefill is safe even with the huge (finite) weights.
    for cacheOn in [false,true]:
      setBufferCacheLimit(ctx,if cacheOn: 1024*1024 else: 0)
      for fault in ["qkv","key","value","rope","gate","up","down","attention_score",
                    "residual_sum","down_sum","prefill_attention_score"]:
        let prefill=fault=="prefill_attention_score"
        let capacity=if prefill: 12 else: 4
        let c=openClDecoderConfig(16,2,1,12,16,capacity)
        var w=makeWeights(c,2)
        for i in 0..<2:
          w.layers[i].norm1=ones([16])
          w.layers[i].norm2=ones([16])
          w.layers[i].wq=zeros([16,16])
          w.layers[i].wk=zeros([16,8])
          w.layers[i].wv=zeros([16,8])
          w.layers[i].wo=zeros([16,16])
          w.layers[i].gate=zeros([16,12])
          w.layers[i].up=zeros([16,12])
          w.layers[i].down=zeros([12,16])
        # Make the first layer's newly staged keys/values nonzero for
        # nonzero inputs, while its residual stays an identity.
        w.layers[0].wk=full([16,8],0.125'f32)
        w.layers[0].wv=full([16,8],0.25'f32)
        let badHost=ones([1,(if prefill: 8 else: 1),16])
        case fault
        of "qkv":
          w.layers[1].wq=full([16,16],3e38'f32)
        of "key":
          w.layers[1].wk=full([16,8],3e38'f32)
        of "value":
          w.layers[1].wv=full([16,8],3e38'f32)
        of "rope":
          # At position one, Q is finite before rotation; cos(1)+sin(1)
          # makes the second component overflow. K/V remain zero.
          for j in 0..<16: w.layers[1].wq.basePtr[j*16+j]=3e38'f32
        of "attention_score","prefill_attention_score":
          # Both projections and RoPE are finite, but Q*K overflows.
          # Layer 1 and layer 2 have already staged KV suffixes when
          # the fused forward marks its output invalid.
          w.layers[1].wq=full([16,16],1e20'f32)
          w.layers[1].wk=full([16,8],1e20'f32)
          w.layers[1].wv=full([16,8],0.25'f32)
        of "residual_sum":
          # Finite projected result, but adding it to a large finite skip
          # overflows. Identity first layer stages its suffix successfully.
          for f in 0..<16: badHost.basePtr[f]=3e38'f32
          for f in 0..<8: w.layers[1].wv.basePtr[f*8+f]=0.25'f32
          w.layers[1].wo=full([16,16],1e38'f32)
        of "down_sum":
          for f in 0..<16: badHost.basePtr[f]=3e38'f32
          w.layers[1].gate.basePtr[0]=1'f32
          w.layers[1].up.basePtr[0]=1'f32
          for f in 0..<16: w.layers[1].down.basePtr[f]=1e38'f32
        of "gate":
          w.layers[1].gate=full([16,12], -3e38'f32)
        of "up":
          # Gate is zero: an unguarded fused activation could conceal an
          # invalid up projection. The explicit operand check must reject.
          w.layers[1].up=full([16,12],3e38'f32)
        of "down":
          w.layers[1].gate=ones([16,12])
          w.layers[1].up=ones([16,12])
          w.layers[1].down=full([12,16],3e38'f32)
        else: doAssert false
        let m=newOpenClDecoder(ctx,c,w)
        let s=newOpenClDecoderSession(m,1,capacity)
        let twin=newOpenClDecoderSession(m,1,capacity)
        let good=toDevice(ctx,zeros([1,1,16]))
        let bad=toDevice(ctx,badHost)
        # Retry the same fragment length in the prefill fault case.
        let retry=if prefill: toDevice(ctx,zeros([1,8,16])) else: good
        close(decodeEmbeddings(s,good))
        close(decodeEmbeddings(twin,good))
        var keys,vals: seq[Tensor]
        for i in 0..<2:
          let prefix=decoderCacheSnapshot(s,i)
          keys.add(toCpu(prefix.key)); vals.add(toCpu(prefix.value))
          close(prefix.key); close(prefix.value)
        let before=deviceBytes(ctx)
        var failed=false
        try: close(decodeEmbeddings(s,bad))
        except OpenClNumericalError: failed=true
        doAssert failed,"Expected overflow rejection at " & fault
        doAssert decoderLength(s)==1 and deviceBytes(ctx)==before
        for i in 0..<2:
          let prefix=decoderCacheSnapshot(s,i)
          exact(toCpu(prefix.key),keys[i]); exact(toCpu(prefix.value),vals[i])
          close(prefix.key); close(prefix.value)
        let recovered=decodeEmbeddings(s,retry)
        let expected=decodeEmbeddings(twin,retry)
        exact(toCpu(recovered),toCpu(expected))
        doAssert decoderLength(s)==(if prefill: 9 else: 2)
        for i in 0..<2:
          let a=decoderCacheSnapshot(s,i)
          let b=decoderCacheSnapshot(twin,i)
          exact(toCpu(a.key),toCpu(b.key)); exact(toCpu(a.value),toCpu(b.value))
          for t in [a.key,a.value,b.key,b.value]: close(t)
        exact(toCpu(bad),badHost)
        for t in [recovered,expected,good,bad,retry]: close(t)
        close(s); close(twin); close(m)
        doAssert deviceBytes(ctx)==0
        inc cases
      trimBufferCache(ctx)
      doAssert bufferCacheSnapshot(ctx).reservedBytes==0
    setBufferCacheLimit(ctx,0)

  block memoryRollback:
    let c=openClDecoderConfig(8,2,1,9,11,5)
    let w=makeWeights(c,2)
    let ids=idsFixture(1,2,c.vocabSize,1)
    let m=newOpenClDecoder(ctx,c,w)
    let modelBytes=deviceBytes(ctx)
    let s=newOpenClDecoderSession(m,1,5)
    let x=toDevice(ctx,ids)
    resetProfile(ctx)
    let y=decode(s,x)
    let peak=int(profileSnapshot(ctx).peakBytes)
    let expected=toCpu(y)
    close(y); close(x); close(s); close(m)
    let small=newOpenClContext(deviceKind=kind,memoryLimit=peak)
    try:
      let a=newOpenClDecoder(small,c,w)
      let z=newOpenClDecoderSession(a,1,5)
      let input=toDevice(small,ids)
      let ballast=toDevice(small,ones([1]))
      let before=deviceBytes(small)
      var failed=false
      try: close(decode(z,input))
      except OpenClMemoryError: failed=true
      doAssert failed and decoderLength(z)==0 and deviceBytes(small)==before
      close(ballast)
      let recovered=decode(z,input)
      exact(toCpu(recovered),expected)
      doAssert decoderLength(z)==2
      close(recovered); close(input); close(z); close(a)
      doAssert deviceBytes(small)==0
    finally: close(small)
    # First layer's K/V fits but the second layer's V cannot be allocated.
    let cachePerLayer=8*5*(c.modelDim div c.queryHeads)
    let limited=newOpenClContext(deviceKind=kind,memoryLimit=modelBytes+cachePerLayer+cachePerLayer div 2)
    try:
      let a=newOpenClDecoder(limited,c,w)
      doAssert deviceBytes(limited)==modelBytes
      var failed=false
      try: close(newOpenClDecoderSession(a,1,5))
      except OpenClMemoryError: failed=true
      doAssert failed and deviceBytes(limited)==modelBytes
      close(a)
      doAssert deviceBytes(limited)==0
    finally: close(limited)
    inc cases

  block invalidInputs:
    let c=openClDecoderConfig(8,2,1,9,11,4)
    var w=makeWeights(c,2)
    rejected: discard openClDecoderConfig(7,2,1,9,11,4)
    rejected: discard openClDecoderConfig(8,2,3,9,11,4)
    rejected: discard openClDecoderConfig(6,2,1,9,11,4)
    rejected: discard openClDecoderConfig(8,2,1,9,16777217,4)
    rejected: discard openClDecoderConfig(8,2,1,9,11,4,epsilon=0'f32)
    rejected: discard openClDecoderConfig(8,2,1,9,11,4,ropeBase=Inf)
    rejected: discard newOpenClDecoder(ctx,c,w,maxRopeTableBytes=1)
    let old=w.layers[1].down
    w.layers[1].down=zeros([2,8])
    resetProfile(ctx)
    rejected: discard newOpenClDecoder(ctx,c,w)
    doAssert profileSnapshot(ctx).allocations==0
    w.layers[1].down=old
    let original=w.finalNorm.basePtr[0]
    w.finalNorm.basePtr[0]=NaN.float32
    rejected: discard newOpenClDecoder(ctx,c,w)
    doAssert profileSnapshot(ctx).allocations==0
    w.finalNorm.basePtr[0]=original
    let m=newOpenClDecoder(ctx,c,w)
    rejected: discard newOpenClDecoderSession(m,0,4)
    rejected: discard newOpenClDecoderSession(m,1,5)
    let s=newOpenClDecoderSession(m,1,4)
    let valid=toDevice(ctx,idsFixture(1,2,c.vocabSize))
    let wrongBatch=toDevice(ctx,zeros([2,2]))
    let tooLong=toDevice(ctx,zeros([1,5]))
    let emptyIds=toDevice(ctx,zeros([1,0]))
    let badRank=toDevice(ctx,zeros([1,2,1]))
    let wrongWidth=toDevice(ctx,zeros([1,2,7]))
    let other=newOpenClContext(deviceKind=kind)
    let foreign=toDevice(other,zeros([1,2]))
    let before=deviceBytes(ctx)
    rejected: discard decode(s,wrongBatch)
    rejected: discard decode(s,tooLong)
    rejected: discard decode(s,emptyIds)
    rejected: discard decode(s,badRank)
    rejected: discard decodeEmbeddings(s,wrongWidth)
    rejected: discard decode(s,foreign)
    rejected: discard decoderCacheSnapshot(s,-1)
    rejected: discard decoderCacheSnapshot(s,2)
    for bad in [-1'f32,11'f32,0.5'f32,1e30'f32,NaN.float32,Inf.float32]:
      let x=toDevice(ctx,full([1,2],bad))
      rejected: discard decode(s,x)
      rejected: discard predict(m,x)
      close(x)
    doAssert decoderLength(s)==0 and deviceBytes(ctx)==before
    let y=decode(s,valid)
    close(y)
    let x=decode(s,valid)
    close(x)
    rejected: discard decode(s,valid)
    doAssert decoderLength(s)==4
    close(foreign); close(other)
    for t in [valid,wrongBatch,tooLong,emptyIds,badRank,wrongWidth]: close(t)
    close(m)
    rejected: discard decoderLength(s)
    close(s)
    doAssert deviceBytes(ctx)==0
    inc cases

  doAssert deviceBytes(ctx)==0 and bufferCacheSnapshot(ctx).reservedBytes==0
  let report = %*{"schema":"nimml-opencl-decoder/v1","success":true,
    "commit":getEnv("GITHUB_SHA","local"),"nim_version":NimVersion,"cases":cases,
    "device":info.name,"platform":info.platform,"version":info.version,
    "is_gpu":info.isGpu,"hardware_qualified":info.isGpu,
    "independent_fp64_logits_and_kv":true,"chunked_vs_full_bitwise":true,
    "multi_layer_atomic_commit":true,"cache_on_off":true,
    "deferred_validation_faults":20,"vector_projection_faults":14,"direct_finite_boundary":[4095,4096,4097],"singleton_layouts":true,
    "fused_projection_dispatch_boundary":[7,8,9],
    "fused_rms_small_rows":true,"fused_attention_score_faults":2,"fused_residual_sum_faults":4,
    "prefill_score_cache_boundary":[511,512,513],"prefill_score_faults":2,
    "gemm8_aligned_and_tail_models":4,"vector_attention_models":4,
    "kernel_cache_interleaved_models":true,
    "decode_profiles":profiles,"outstanding_device_bytes":deviceBytes(ctx)}
  report["decoder_kernel_cache"] = %decoderKernelCacheSnapshot(ctx)
  let path=getEnv("NIMML_OPENCL_DECODER_REPORT")
  if path.len>0: writeFile(path,$report)
  echo "PASS OpenCL decoder: ",cases," groups; hardware GPU: ",info.isGpu
finally: close(ctx)
