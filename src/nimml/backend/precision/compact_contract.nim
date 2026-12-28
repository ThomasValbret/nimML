## Runtime-dispatched compact storage, FP32 arithmetic. One dispatch per
## contraction; bounded four-row / 64-K panels; scalar tails and replay.
import ../dispatch
import ../../core/[tensor, float16]

type
  CompactKernel* = proc(dst, broadcast, lanes: pointer;
      k, rs, bs, ks, ls, os, ol: int64;
      rows, bk, lk, add, compensated: cint): uint64 {.cdecl, gcsafe, raises: [].}
  CompactDecode* = proc(dst, src: pointer; kind: cint) {.cdecl, gcsafe, raises: [].}
  CompactDispatch* = object
    kernel*: CompactKernel
    decode*: CompactDecode
    isa*: CpuIsa
    lanes*: int
    nativeF16Conversion*: bool
  CompactStats* = object
    isa*: CpuIsa
    nativeCells*, scalarCells*, replayedCells*: int
    nativeF16Conversion*: bool

when (defined(amd64) or defined(arm64) or defined(aarch64)) and
    (defined(gcc) or defined(clang)):
  import std/os
  const path = currentSourcePath().parentDir / "compact_contract.c"
  const flags = when defined(nimmlGemvComparison) and not defined(nimmlLot74Bench):
      "-ffp-contract=off -fno-fast-math -DNML_FREEZE_73"
    else:
      "-ffp-contract=off -fno-fast-math"
  {.compile(path, flags).}
  template declaration(name, decoder: untyped) =
    proc name(dst, broadcast, lanes: pointer;
        k, rs, bs, ks, ls, os, ol: int64;
        rows, bk, lk, add, compensated: cint): uint64 {.importc, cdecl, gcsafe, raises: [].}
    proc decoder(dst, src: pointer; kind: cint) {.importc, cdecl, gcsafe, raises: [].}
  when defined(amd64):
    declaration(nml_compact_avx2,nml_compact_avx2_decode)
    declaration(nml_compact_avx512,nml_compact_avx512_decode)
    declaration(nml_compact_avx2h,nml_compact_avx2h_decode)
    declaration(nml_compact_avx512h,nml_compact_avx512h_decode)
  else:
    declaration(nml_compact_neon,nml_compact_neon_decode)

proc compactDispatch*(hasF16: bool; allowF16c = true): CompactDispatch =
  when not defined(nimmlForceScalar):
    let isa = resolveForcedIsa(activeIsa())
    when defined(amd64) and (defined(gcc) or defined(clang)):
      let fastHalf = hasF16 and allowF16c and hardwareF16c()
      if isa == isaAvx512Fma:
        return CompactDispatch(isa:isa,lanes:16,nativeF16Conversion:fastHalf,
          kernel:(if fastHalf: nml_compact_avx512h else: nml_compact_avx512),
          decode:(if fastHalf: nml_compact_avx512h_decode else: nml_compact_avx512_decode))
      if isa == isaAvx2Fma:
        return CompactDispatch(isa:isa,lanes:8,nativeF16Conversion:fastHalf,
          kernel:(if fastHalf: nml_compact_avx2h else: nml_compact_avx2),
          decode:(if fastHalf: nml_compact_avx2h_decode else: nml_compact_avx2_decode))
    when (defined(arm64) or defined(aarch64)) and (defined(gcc) or defined(clang)):
      if isa == isaNeon:
        return CompactDispatch(isa:isa,lanes:4,kernel:nml_compact_neon,decode:nml_compact_neon_decode)
  CompactDispatch(isa:isaScalar)

template storageKind(T: typedesc): cint =
  when T is float32: 0.cint
  elif T is Float16: 1.cint
  elif T is BFloat16: 2.cint
  else: {.error: "unsupported compact storage".}

template compactContraction*(stats, dst, a, b, m, k, n, ar, ac, br, bc, add, compensated, fallback: untyped) =
  block:
    stats = CompactStats(isa:isaScalar)
    let compactAp = a.unsafeStorage.data
    let compactBp = b.unsafeStorage.data
    let compactCp = dst.basePtr
    const ak = storageKind(typeof(compactAp[0]))
    const bk = storageKind(typeof(compactBp[0]))
    let dispatch = if k >= 8: compactDispatch(ak == 1 or bk == 1)
                   else: CompactDispatch(isa:isaScalar)
    let lanes = dispatch.lanes
    template scalar(i,j: int) =
      fallback(i,j)
      inc stats.scalarCells
    template group(maskExpr, rowCount, alongN, i0, j0: untyped) =
      block:
        let mask = maskExpr
        let count = rowCount*lanes
        let full = if count == 64: high(uint64) else: (1'u64 shl count)-1
        if mask == full:
          stats.nativeCells += count
        else:
          for r in 0..<rowCount:
            for l in 0..<lanes:
              if (mask and (1'u64 shl (r*lanes+l))) != 0:
                inc stats.nativeCells
              else:
                inc stats.replayedCells
                when alongN: scalar(i0+r,j0+l)
                else: scalar(i0+l,j0+r)
    if dispatch.kernel != nil and (m >= lanes or n >= lanes):
      stats.isa = dispatch.isa
      stats.nativeF16Conversion = dispatch.nativeF16Conversion
      let addFlag = cint(ord(add))
      let compFlag = cint(ord(compensated))
      if n >= lanes and (bc == 1 or ar != 1 or m < lanes):
        var i = 0
        while i < m:
          let rows = min(4,m-i)
          var j = 0
          while n-j >= lanes:
            group(dispatch.kernel(offsetPtr(compactCp,i*n+j),
              offsetPtr(compactAp,a.offset+i*ar),offsetPtr(compactBp,b.offset+j*bc),
              int64(k),int64(ar),int64(ac),int64(br),int64(bc),int64(n),1'i64,
              cint(rows),ak,bk,addFlag,compFlag),rows,true,i,j)
            j += lanes
          for r in 0..<rows:
            for tail in j..<n: scalar(i+r,tail)
          i += rows
      else:
        var j = 0
        while j < n:
          let rows = min(4,n-j)
          var i = 0
          while m-i >= lanes:
            group(dispatch.kernel(offsetPtr(compactCp,i*n+j),
              offsetPtr(compactBp,b.offset+j*bc),offsetPtr(compactAp,a.offset+i*ar),
              int64(k),int64(bc),int64(br),int64(ac),int64(ar),1'i64,int64(n),
              cint(rows),bk,ak,addFlag,compFlag),rows,false,i,j)
            i += lanes
          for tail in i..<m:
            for r in 0..<rows: scalar(tail,j+r)
          j += rows
    else:
      for i in 0..<m:
        for j in 0..<n: scalar(i,j)
