## Codecs for fitted models whose parameter fields are already public.
import ./[persist_codec,linear,kmeans,knn,naivebayes]
import ../core/tensor

proc classicWidth*(m:LinearRegression):int =
  codecCheck(matrixWidth(m.w)==1 and m.w.shape[0]>=2,"invalid linear model weights")
  m.w.shape[0]-1
proc encodeClassicPayload*(w:var ClassicWriter;m:LinearRegression) =
  discard classicWidth(m)
  w.putTensor(m.w); w.putF64(m.r2)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[LinearRegression]):LinearRegression =
  result.w=r.getTensor(float32); result.r2=r.getF64()
  discard classicWidth(result)

proc classicWidth*(m:LogisticRegression):int =
  codecCheck(matrixWidth(m.w)==1,"invalid logistic model weights")
  m.w.shape[0]
proc encodeClassicPayload*(w:var ClassicWriter;m:LogisticRegression) =
  discard classicWidth(m)
  w.putTensor(m.w); w.putF32(m.b); w.putSeq32(m.losses)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[LogisticRegression]):LogisticRegression =
  result.w=r.getTensor(float32); result.b=r.getF32(); result.losses=r.getSeq32()
  discard classicWidth(result)

proc classicWidth*(m:KMeans):int =
  result=matrixWidth(m.centers)
  codecCheck(m.k>0 and m.centers.shape[0]==m.k and m.nIter>=0,
    "invalid KMeans model")
proc encodeClassicPayload*(w:var ClassicWriter;m:KMeans) =
  discard classicWidth(m)
  w.putInt(m.k); w.putTensor(m.centers); w.putF32(m.inertia); w.putInt(m.nIter)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[KMeans]):KMeans =
  result.k=r.getInt(); result.centers=r.getTensor(float32)
  result.inertia=r.getF32(); result.nIter=r.getInt()
  discard classicWidth(result)

proc classicWidth*(m:KNN):int =
  result=matrixWidth(m.X)
  checkedLabels(m.y,m.X.shape[0])
  codecCheck(m.k>=1 and m.k<=m.X.shape[0],"invalid KNN k")
proc encodeClassicPayload*(w:var ClassicWriter;m:KNN) =
  discard classicWidth(m)
  w.putInt(m.k); w.putTensor(m.X); w.putTensor(m.y)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[KNN]):KNN =
  result.k=r.getInt(); result.X=r.getTensor(float32); result.y=r.getTensor(float32)
  discard classicWidth(result)

proc classicWidth*(m:GaussianNB):int =
  result=matrixWidth(m.mean)
  checkIds(m.classes)
  checkedShape(m.mean,[m.classes.len,result])
  checkedShape(m.varr,[m.classes.len,result])
  codecCheck(m.logPrior.len==m.classes.len and finiteNumber(m.smoothing) and m.smoothing>0,
    "invalid Gaussian NB parameters")
  let variance=m.varr.contiguous
  for i in 0..<variance.numel:
    codecCheck(finiteNumber(variance.basePtr[i]) and variance.basePtr[i]>=0,"invalid Gaussian NB variance")
  for prior in m.logPrior: codecCheck(finiteNumber(prior) and prior<=0,"invalid Gaussian NB prior")
proc encodeClassicPayload*(w:var ClassicWriter;m:GaussianNB) =
  discard classicWidth(m)
  w.putIds(m.classes); w.putTensor(m.mean); w.putTensor(m.varr)
  w.putSeq64(m.logPrior); w.putF32(m.smoothing)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[GaussianNB]):GaussianNB =
  result.classes=r.getIds(); result.mean=r.getTensor(float32); result.varr=r.getTensor(float32)
  result.logPrior=r.getSeq64(); result.smoothing=r.getF32()
  discard classicWidth(result)
