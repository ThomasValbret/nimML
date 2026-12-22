## Internal, versioned binary model codec. No deserialization of executable
## objects, native pointers, closures, arbitrary object graphs or RNG state.
import std/math
import ../core/[alloc,tensor]
import ../io/hash_sha256

const
  ClassicModelVersion* = 1'u32
  ClassicMagic = "NIMCML\0\0"
  ClassicHeader = 24
  ClassicDigest = 64
  ClassicOverhead* = ClassicHeader+ClassicDigest

type
  ClassicFormatError* = object of ValueError
  ClassicModelLimits* = object
    maxBytes*:int
    maxItems*:int
    maxNodes*:int
  # Wire IDs are stable; never reorder or reuse them.
  ClassicModelTag* = enum
    cmLinear=1, cmLogistic=2, cmKMeans=3, cmKNN=4, cmGaussianNB=5,
    cmMultinomialNB=6, cmTree=7, cmForest=8, cmPCA=9, cmStandardize=10,
    cmMinMax=11, cmLinearSVM=12, cmKernelSVM=13, cmBoostRegressor=14,
    cmBoostClassifier=15, cmTemperature=16, cmPipeline=17, cmPlatt=18, cmIsotonic=19, cmDBSCAN=20, cmAgglomerative=21, cmIsolationForest=22, cmLOF=23, cmFeatureSelector=24, cmKernelPCA=25, cmRandomProjection=26, cmRandomFourierFeatures=27, cmNystrom=28, cmOnlineLinear=29, cmMiniBatchKMeans=30, cmRegularizedRegression=31, cmIncrementalStandardizer=32, cmIncrementalGaussianNB=33, cmIncrementalMultinomialNB=34, cmRegularizedLogistic=35, cmSparseColumnScale=36, cmSparseFeatureSelection=37, cmSparsePipeline=38, cmWeightedIncrementalStandardizer=39, cmWeightedIncrementalGaussianNB=40, cmWeightedIncrementalMultinomialNB=41, cmWeightedKNN=42, cmWeightedKMeans=43, cmWeightedOnlineLinear=44, cmWeightedMiniBatchKMeans=45, cmIncrementalPipeline=46
  ClassicWriter* = object
    data:string
    limits:ClassicModelLimits
    nodes:int
  ClassicReader* = object
    data:string
    pos,last:int
    limits:ClassicModelLimits
    nodes:int

proc classicLimits*(maxBytes=256*1024*1024;maxItems=1_000_000;maxNodes=1_000_000):ClassicModelLimits =
  ClassicModelLimits(maxBytes:maxBytes,maxItems:maxItems,maxNodes:maxNodes)
proc codecCheck*(condition:bool;message:string) =
  if not condition: raise newException(ClassicFormatError,message)
proc checkLimits*(l:ClassicModelLimits) =
  codecCheck(l.maxBytes>=ClassicOverhead and l.maxItems>=1 and l.maxNodes>=1,
    "invalid classic model limits")
proc finiteNumber*(v:float64):bool {.inline.} =
  classify(v) notin {fcNan,fcInf,fcNegInf}

proc reserve(w:ClassicWriter;n:int) {.inline.} =
  codecCheck(n>=0 and n<=w.limits.maxBytes-ClassicDigest-w.data.len,"classic model exceeds byte limit")
proc remain*(r:ClassicReader):int {.inline.} = r.last-r.pos
proc require(r:ClassicReader;n:int) {.inline.} =
  codecCheck(n>=0 and n<=r.remain,"truncated classic model")
proc putU32*(w:var ClassicWriter;v:uint32) =
  w.reserve(4)
  for i in 0..<4: w.data.add(char((v shr (8*i)) and 255'u32))
proc putU64(w:var ClassicWriter;v:uint64) =
  w.reserve(8)
  for i in 0..<8: w.data.add(char((v shr (8*i)) and 255'u64))
proc getU32*(r:var ClassicReader):uint32 =
  r.require(4)
  for i in 0..<4: result=result or (uint32(ord(r.data[r.pos+i])) shl (8*i))
  r.pos+=4
proc getU64(r:var ClassicReader):uint64 =
  r.require(8)
  for i in 0..<8: result=result or (uint64(ord(r.data[r.pos+i])) shl (8*i))
  r.pos+=8
proc putInt*(w:var ClassicWriter;v:int) = w.putU64(cast[uint64](int64(v)))
proc getInt*(r:var ClassicReader):int =
  let v=cast[int64](r.getU64())
  when sizeof(int)<8:
    codecCheck(v>=int64(low(int)) and v<=int64(high(int)),"integer outside host range")
  int(v)
proc putCount*(w:var ClassicWriter;n:int) =
  codecCheck(n>=0 and n<=w.limits.maxItems,"classic model item limit exceeded")
  w.putInt(n)
proc getCount*(r:var ClassicReader;minBytes=1):int =
  result=r.getInt()
  codecCheck(minBytes>0 and result>=0 and result<=r.limits.maxItems and
    result<=r.remain div minBytes,"invalid classic model item count")
proc putBool*(w:var ClassicWriter;v:bool) =
  w.reserve(1)
  w.data.add(char(ord(v)))
proc getBool*(r:var ClassicReader):bool =
  r.require(1)
  let v=ord(r.data[r.pos]); inc r.pos
  codecCheck(v in [0,1],"invalid classic model boolean")
  v==1
proc putF32*(w:var ClassicWriter;v:float32) =
  codecCheck(finiteNumber(float64(v)),"nonfinite classic model value")
  w.putU32(cast[uint32](v))
proc getF32*(r:var ClassicReader):float32 =
  result=cast[float32](r.getU32())
  codecCheck(finiteNumber(float64(result)),"nonfinite classic model value")
proc putF64*(w:var ClassicWriter;v:float64) =
  codecCheck(finiteNumber(v),"nonfinite classic model value")
  w.putU64(cast[uint64](v))
proc getF64*(r:var ClassicReader):float64 =
  result=cast[float64](r.getU64())
  codecCheck(finiteNumber(result),"nonfinite classic model value")

proc chargeNode*(w:var ClassicWriter) =
  codecCheck(w.nodes<w.limits.maxNodes,"classic tree node limit exceeded")
  inc w.nodes
proc chargeNode*(r:var ClassicReader) =
  codecCheck(r.nodes<r.limits.maxNodes,"classic tree node limit exceeded")
  inc r.nodes

proc putSeq32*(w:var ClassicWriter;xs:openArray[float32]) =
  w.putCount(xs.len)
  codecCheck(xs.len<=(w.limits.maxBytes-ClassicDigest-w.data.len) div 4,"classic sequence exceeds byte limit")
  for x in xs: w.putF32(x)
proc getSeq32*(r:var ClassicReader):seq[float32] =
  let n=r.getCount(4)
  result=newSeq[float32](n)
  for i in 0..<n: result[i]=r.getF32()
proc putSeq64*(w:var ClassicWriter;xs:openArray[float64]) =
  w.putCount(xs.len)
  codecCheck(xs.len<=(w.limits.maxBytes-ClassicDigest-w.data.len) div 8,"classic sequence exceeds byte limit")
  for x in xs: w.putF64(x)
proc getSeq64*(r:var ClassicReader):seq[float64] =
  let n=r.getCount(8)
  result=newSeq[float64](n)
  for i in 0..<n: result[i]=r.getF64()
proc checkIds*(ids:openArray[int];minClasses=1) =
  codecCheck(ids.len>=minClasses,"too few classes in model")
  for i,id in ids:
    # Predictions use Float32 labels; reject imprecise class IDs (and
    # values outside the conversion domain) before any narrowing cast.
    let f=float64(Scalar(id))
    codecCheck(f>=float64(low(int)) and f< -float64(low(int)) and int(f)==id,
      "class ID not representable in Float32")
    codecCheck(i==0 or ids[i-1]<id,"class IDs must be strictly sorted")
proc putIds*(w:var ClassicWriter;ids:openArray[int];minClasses=1) =
  checkIds(ids,minClasses)
  w.putCount(ids.len)
  for id in ids: w.putInt(id)
proc getIds*(r:var ClassicReader;minClasses=1):seq[int] =
  let n=r.getCount(8)
  result=newSeq[int](n)
  for i in 0..<n: result[i]=r.getInt()
  checkIds(result,minClasses)

proc putTensor*[T:float32|float64](w:var ClassicWriter;x:TensorOf[T]) =
  codecCheck(x!=nil and x.shape.len in [1,2],"invalid classic model tensor rank")
  let rank=x.shape.len
  w.putU32(uint32(rank))
  for d in x.shape:
    codecCheck(d>=0 and d<=w.limits.maxBytes div sizeof(T),"classic tensor dimension exceeds limit")
    w.putInt(d)
  codecCheck(x.numel<=(w.limits.maxBytes-ClassicDigest-w.data.len) div sizeof(T),
    "classic tensor exceeds byte limit")
  let t=x.contiguous
  for i in 0..<t.numel:
    when T is float32: w.putF32(t.basePtr[i])
    else: w.putF64(t.basePtr[i])
proc getTensor*[T:float32|float64](r:var ClassicReader;_:typedesc[T]):TensorOf[T] =
  let rank=r.getU32()
  codecCheck(rank in [1'u32,2'u32],"invalid classic model tensor rank")
  var shape:seq[int]
  var n=1
  for i in 0..<int(rank):
    let d=r.getInt()
    codecCheck(d>=0 and d<=r.limits.maxBytes div sizeof(T),"invalid classic tensor dimension")
    codecCheck(d==0 or n<=high(int) div d,"classic tensor extent overflow")
    n*=d
    shape.add(d)
  codecCheck(n<=r.remain div sizeof(T),"truncated classic model tensor")
  result=emptyOf[T](shape)
  for i in 0..<n:
    when T is float32: result.basePtr[i]=r.getF32()
    else: result.basePtr[i]=r.getF64()

proc checkedShape*[T](t:TensorOf[T];shape:openArray[int]) =
  codecCheck(t!=nil and t.shape== @shape,"classic model tensor shape mismatch")
proc matrixWidth*[T](t:TensorOf[T];allowEmptyRows=false):int =
  codecCheck(t!=nil and t.shape.len==2 and t.shape[1]>0 and
    (allowEmptyRows or t.shape[0]>0),"invalid classic model matrix")
  t.shape[1]
proc vectorWidth*[T](t:TensorOf[T]):int =
  codecCheck(t!=nil and t.shape.len==1 and t.shape[0]>0,"invalid classic model vector")
  t.shape[0]
proc checkedLabels*(t:Tensor;rows:int) =
  codecCheck(t!=nil and t.shape.len in [1,2] and t.shape[0]==rows and
    (t.shape.len==1 or t.shape[1]==1),"invalid classic model labels shape")
proc writeTag*(w:var ClassicWriter;tag:ClassicModelTag) = w.putU32(uint32(ord(tag)))
proc readTag*(r:var ClassicReader):ClassicModelTag =
  let v=r.getU32()
  codecCheck(v>=uint32(ord(low(ClassicModelTag))) and v<=uint32(ord(high(ClassicModelTag))),
    "unknown classic model kind")
  ClassicModelTag(v)
proc digestPrefix(s:string;n:int):string =
  # No extra full-size copy for hashing. Header always makes n positive.
  codecCheck(n>0 and n<=s.len,"invalid classic digest range")
  let p=cast[ptr UncheckedArray[byte]](unsafeAddr s[0])
  sha256(p.toOpenArray(0,n-1))

proc beginClassicWrite*(tag:ClassicModelTag;l:ClassicModelLimits):ClassicWriter =
  checkLimits(l)
  result.limits=l
  result.data=ClassicMagic
  result.putU32(ClassicModelVersion)
  result.writeTag(tag)
  result.putU64(0)
proc finishClassicWrite*(w:sink ClassicWriter):string =
  let n=uint64(w.data.len-ClassicHeader)
  for i in 0..<8: w.data[16+i]=char((n shr (8*i)) and 255'u64)
  let digest=digestPrefix(w.data,w.data.len)
  w.data.add(digest)
  result=move(w.data)

proc beginClassicRead*(data:sink string;tag:ClassicModelTag;l:ClassicModelLimits):ClassicReader =
  checkLimits(l)
  codecCheck(data.len>=ClassicOverhead and data.len<=l.maxBytes,"invalid classic model file size")
  codecCheck(data[0..<ClassicMagic.len]==ClassicMagic,"invalid classic model magic")
  result=ClassicReader(data:move(data),pos:ClassicMagic.len,limits:l)
  # Compute end after moving string ownership.
  result.last=result.data.len-ClassicDigest
  codecCheck(result.getU32()==ClassicModelVersion,"unsupported classic model version")
  codecCheck(result.readTag()==tag,"unexpected classic model kind")
  codecCheck(result.getU64()==uint64(result.last-ClassicHeader),"invalid classic payload length")
  codecCheck(digestPrefix(result.data,result.last)==result.data[result.last..^1],"classic model checksum mismatch")
proc finishClassicRead*(r:ClassicReader) =
  codecCheck(r.remain==0,"unexpected trailing classic model payload")
