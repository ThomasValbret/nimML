## Détection ISA à l'exécution (CPUID x86 + getauxval aarch64).
## Commentaires et messages en français.

type CpuIsa* = enum
  isaScalar
  isaAvx2Fma
  isaAvx512Fma
  isaNeon
  isaSve

type CpuCacheInfo* = object
  ## Tailles de cache détectées (octets) ; 0 si inconnues.
  l1Data*: int
  l2*: int
  l3*: int

proc cpuidLeaf(leaf, subleaf: uint32): tuple[eax, ebx, ecx, edx: uint32] =
  when defined(amd64) or defined(i386):
    var a, b, c, d: uint32
    {.emit: """
      unsigned int leaf = (unsigned int)`leaf`;
      unsigned int sub = (unsigned int)`subleaf`;
      unsigned int eax, ebx, ecx, edx;
      #if defined(__GNUC__) || defined(__clang__)
      __asm__ volatile("cpuid"
        : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
        : "a"(leaf), "c"(sub));
      #else
      eax = ebx = ecx = edx = 0;
      #endif
      `a` = eax; `b` = ebx; `c` = ecx; `d` = edx;
    """.}
    (a, b, c, d)
  else:
    (0'u32, 0'u32, 0'u32, 0'u32)

proc xgetbv0(): uint64 =
  when defined(amd64) or defined(i386):
    var xcr0: uint64
    {.emit: """
      unsigned int eax, edx;
      #if defined(__GNUC__) || defined(__clang__)
      __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
      `xcr0` = ((unsigned long long)edx << 32) | eax;
      #else
      `xcr0` = 0;
      #endif
    """.}
    xcr0
  else:
    0'u64

proc osSupportsYmm(): bool =
  (xgetbv0() and 0x6'u64) == 0x6'u64

proc osSupportsZmm(): bool =
  (xgetbv0() and 0xe6'u64) == 0xe6'u64

proc hardwareAvx2Fma*: bool =
  when defined(amd64) or defined(i386):
    let leaf1 = cpuidLeaf(1, 0)
    let leaf7 = cpuidLeaf(7, 0)
    let avx = (leaf1.ecx and (1'u32 shl 28)) != 0
    let fma = (leaf1.ecx and (1'u32 shl 12)) != 0
    let avx2 = (leaf7.ebx and (1'u32 shl 5)) != 0
    let osxsave = (leaf1.ecx and (1'u32 shl 27)) != 0
    if not (avx and fma and avx2 and osxsave): return false
    osSupportsYmm()
  else:
    false

proc hardwareAvx512Fma*: bool =
  when defined(amd64) or defined(i386):
    if not hardwareAvx2Fma(): return false
    let leaf1 = cpuidLeaf(1, 0)
    let leaf7 = cpuidLeaf(7, 0)
    let osxsave = (leaf1.ecx and (1'u32 shl 27)) != 0
    if not osxsave: return false
    let f = (leaf7.ebx and (1'u32 shl 16)) != 0
    let dq = (leaf7.ebx and (1'u32 shl 17)) != 0
    let bw = (leaf7.ebx and (1'u32 shl 30)) != 0
    let vl = (leaf7.ebx and (1'u32 shl 31)) != 0
    if not (f and dq and bw and vl): return false
    osSupportsZmm()
  else:
    false

proc hardwareAvx512Vnni*: bool =
  when defined(amd64) or defined(i386):
    if not hardwareAvx512Fma(): return false
    let leaf7 = cpuidLeaf(7, 0)
    (leaf7.ecx and (1'u32 shl 11)) != 0
  else:
    false

proc hardwareAvx512Bf16*: bool =
  when defined(amd64) or defined(i386):
    if not hardwareAvx512Fma(): return false
    let leaf7 = cpuidLeaf(7, 1)
    (leaf7.eax and (1'u32 shl 5)) != 0
  else:
    false

proc hardwareNeon*: bool =
  ## ASIMD/NEON : toujours présent sur AArch64 (Apple Silicon inclus).
  when defined(arm64) or defined(aarch64):
    true
  else:
    false

when (defined(arm64) or defined(aarch64)) and defined(linux):
  # Sans header dans importc : l'emit+auxv provoquait « incompatible implicit declaration »
  # sur aarch64-linux (glibc). Constantes AT_HWCAP / AT_HWCAP2 = 16 / 26.
  proc getauxval(atype: culong): culong {.importc: "getauxval", cdecl.}
  const
    AtHwcap = 16.culong
    AtHwcap2 = 26.culong
    HwcapSve = 1.culong shl 22
    Hwcap2Asimddp = 1.culong shl 4

proc hardwareSve*: bool =
  ## SVE via AT_HWCAP (Linux). Absent sur Apple Silicon actuel.
  when defined(arm64) or defined(aarch64):
    when defined(macosx):
      false
    elif defined(linux):
      (getauxval(AtHwcap) and HwcapSve) != 0
    else:
      false
  else:
    false

proc hardwareDotProd*: bool =
  ## ARM DotProd (INT8) — AT_HWCAP2 bit 4 sur Linux ; sur Apple : présent depuis M1.
  when defined(arm64) or defined(aarch64):
    when defined(macosx):
      true
    elif defined(linux):
      (getauxval(AtHwcap2) and Hwcap2Asimddp) != 0
    else:
      false
  else:
    false

proc detectCpuCacheInfo*: CpuCacheInfo =
  result = CpuCacheInfo()
  when defined(amd64) or defined(i386):
    for i in 0'u32 .. 8'u32:
      let leaf = cpuidLeaf(4, i)
      let cacheType = leaf.eax and 0x1f'u32
      if cacheType == 0: break
      let level = (leaf.eax shr 5) and 0x7'u32
      let lineSize = int((leaf.ebx and 0xfff'u32) + 1)
      let partitions = int(((leaf.ebx shr 12) and 0x3ff'u32) + 1)
      let ways = int(((leaf.ebx shr 22) and 0x3ff'u32) + 1)
      let sets = int(leaf.ecx + 1)
      let size = lineSize * partitions * ways * sets
      if cacheType == 1 and level == 1: result.l1Data = size
      elif level == 2: result.l2 = size
      elif level == 3: result.l3 = size
  ## ARM : tailles via couche OS (thème Linux) ; 0 ici.

proc detectCpuIsa*: CpuIsa =
  when defined(nimmlForceScalar):
    isaScalar
  elif defined(nimmlForceAvx2):
    if hardwareAvx2Fma(): isaAvx2Fma else: isaScalar
  elif defined(nimmlForceAvx512):
    if hardwareAvx512Fma(): isaAvx512Fma
    elif hardwareAvx2Fma(): isaAvx2Fma
    else: isaScalar
  elif defined(nimmlForceNeon):
    if hardwareNeon(): isaNeon else: isaScalar
  else:
    when defined(amd64) or defined(i386):
      if hardwareAvx512Fma(): isaAvx512Fma
      elif hardwareAvx2Fma(): isaAvx2Fma
      else: isaScalar
    elif defined(arm64) or defined(aarch64):
      ## SVE détecté pour diagnostics ; noyaux runtime = NEON (contrat stable).
      ## isaSve réservé pour une future TU SVE dédiée.
      if hardwareNeon(): isaNeon else: isaScalar
    else:
      isaScalar

proc cpuIsaName*(isa: CpuIsa): string =
  case isa
  of isaScalar: "scalar"
  of isaAvx2Fma: "avx2+fma"
  of isaAvx512Fma: "avx512+fma"
  of isaNeon: "neon"
  of isaSve: "sve"
