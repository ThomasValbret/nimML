## Compare two builds of the same translation unit, one feature apart.
## Resolve symbols and validate the logical extent before starting the timer.
import std/[dynlib, json, monotimes, os, strutils, times]
import nimml/backend/[dispatch, cpu_features]
import nimml/backend/precision/ordered_contract

proc full(n:int):uint64 =
  if n==64:high(uint64) else:(1'u64 shl n)-1

proc measure[F:SomeFloat](libs:array[2,LibHandle]; isa:CpuIsa; mode:string;
    seed:int; quick:bool; _:typedesc[F]) =
  const wide=F is float64
  const dtype=if wide:"f64" else:"f32"
  let arch=case isa
    of isaAvx512Fma:"avx512"
    of isaAvx2Fma:"avx2"
    of isaNeon:"neon"
    else:raise newException(ValueError,"unsupported ISA")
  var cases:seq[(string,int,int)]
  for (k,n) in [(64,64),(128,128),(512,256),(512,512),(512,768),(768,512)]:
    for op in ["native","precise"]:cases.add((op,k,n))
  for op in ["strict","accurate","ordered"]:cases.add((op,128,64))
  when not wide:cases.add(("widen",128,64))
  cases.add(("small",120,60))
  cases.add(("kv",128,64))
  for (op,k,n) in cases:
    let accurate=op in ["precise","accurate","small","kv"]
    let tile=op in ["strict","accurate"]
    let mixed=op in ["ordered","widen"]
    let rows=if tile:(if accurate:2 else:4) else:1
    let lanes=strictTileDispatch(wide,accurate or mixed,isa).lanes
    let suffix=if wide:"residual" else:"wide"
    let width=if tile or mixed:lanes elif op in ["small","kv"]:n
              else:lanes*strictGemvDispatch(wide,accurate,isa).vectors
    let symbol=case op
      of "small","kv":"nml_" & op & "_" & arch & "_" & suffix
      of "ordered","widen":"nml_ordered_" & arch & "_" & (if op=="widen":"wide" else:dtype)
      of "strict","accurate":"nml_" & op & "_" & arch & "_" & dtype
      else:"nml_gemv_" & arch & "_" & (if accurate:suffix else:dtype)
    doAssert width>0 and n mod width==0 and rows*width<=64
    var x=newSeq[F](rows*k)
    var w=newSeq[F](k*n)
    # Offset all outputs by one element and preserve sentinels either side.
    var y=[newSeq[F](rows*n+2),newSeq[F](rows*n+2)]
    var z=[newSeq[float64](n+2),newSeq[float64](n+2)]
    for j in 0..<x.len:x[j]=F((j*17+seed*3) mod 251-125)/F(97)
    for j in 0..<w.len:w[j]=F((j*37+seed*11) mod 271-135)/F(99)
    let iters=if quick:1 else:max(2,524288 div (k*n*rows))
    let reps=if quick:2 else:10
    var fn:array[2,pointer]
    for b in 0..1:fn[b]=checkedSymAddr(libs[b],symbol.cstring)
    var runs=newJArray()
    for rep in -2..<reps:
      for pos in 0..1:
        let b=(seed div 2+rep+pos+2) mod 2
        let p=fn[b]
        let xp=addr x[0]
        let wp=addr w[0]
        for j in 0..<y[b].len:y[b][j]=F(b+1)
        for j in 0..<z[b].len:z[b][j]=float64(b+1)
        var mask=high(uint64)
        var j:int
        template timeGroups(call:untyped) =
          for it in 0..<iters:
            j=0
            while j<n:
              mask=mask and uint64(call)
              j+=width
        let start=getMonoTime()
        if mixed:
          timeGroups(cast[OrderedKernel](p)(addr z[b][1+j],xp,addr w[j],k,1,n,1,1,0))
        elif tile:
          timeGroups(cast[StrictTileKernel](p)(addr y[b][1+j],xp,addr w[j],k,k,1,n,1,n,1,rows.cint,0))
        elif op=="small":
          timeGroups(cast[SmallGemvKernel](p)(addr y[b][1],xp,wp,k.cint,n.cint,n.cint))
        elif op=="kv":
          timeGroups(cast[Kv64Kernel](p)(addr y[b][1],xp,wp))
        else:
          timeGroups(cast[StrictGemvKernel](p)(addr y[b][1+j],xp,addr w[j],k,1,n,0))
        let ns=(getMonoTime()-start).inNanoseconds
        doAssert ns>0 and mask==full(width*rows)
        doAssert y[b][0]==F(b+1) and y[b][^1]==F(b+1)
        doAssert z[b][0]==float64(b+1) and z[b][^1]==float64(b+1)
        if rep>=0:runs.add(%*[b,ns])
      if mixed:doAssert equalMem(addr z[0][1],addr z[1][1],n*sizeof(float64))
      else:doAssert equalMem(addr y[0][1],addr y[1][1],rows*n*sizeof(F))
    echo $(%*{"mode":mode,"seed":seed,"arch":arch,"op":op,"dtype":dtype,
      "k":k,"n":n,"rows":rows,"width":width,"iters":iters,"runs":runs})

when isMainModule:
  if paramCount()==1 and paramStr(1)=="--lot73-backends":
    echo "backendAuto"
    if resolveForcedIsa(isaAvx2Fma)==isaAvx2Fma:echo "backendAvx2"
    if resolveForcedIsa(isaAvx512Fma)==isaAvx512Fma:echo "backendAvx512"
    if resolveForcedIsa(isaNeon)==isaNeon:echo "backendNeon"
    quit(0)
  doAssert paramCount()==5
  let libs=[loadLib(paramStr(1)),loadLib(paramStr(2))]
  doAssert libs[0]!=nil and libs[1]!=nil and libs[0]!=libs[1]
  for isa in [isaAvx2Fma,isaAvx512Fma,isaNeon]:
    if resolveForcedIsa(isa)!=isa:continue
    measure(libs,isa,paramStr(3),parseInt(paramStr(4)),paramStr(5)=="smoke",float32)
    measure(libs,isa,paramStr(3),parseInt(paramStr(4)),paramStr(5)=="smoke",float64)
  for lib in libs:unloadLib(lib)
