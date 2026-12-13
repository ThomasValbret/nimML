## Détection ISA à l'exécution (CPUID x86) — audit M9 / roadmap backends.
## Sur non-x86, seul le chemin scalaire est annoncé.

type CpuIsa* = enum
  isaScalar
  isaAvx2Fma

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

proc hardwareAvx2Fma*: bool =
  ## True si le CPU annonce AVX2 + FMA (bits CPUID).
  when defined(amd64) or defined(i386):
    let leaf1 = cpuidLeaf(1, 0)
    let leaf7 = cpuidLeaf(7, 0)
    # ECX.FMA bit 12 (leaf 1), EBX.AVX2 bit 5 (leaf 7), ECX.AVX bit 28 (leaf 1)
    let avx = (leaf1.ecx and (1'u32 shl 28)) != 0
    let fma = (leaf1.ecx and (1'u32 shl 12)) != 0
    let avx2 = (leaf7.ebx and (1'u32 shl 5)) != 0
    # OSXSAVE + XGETBV pour XMM/YMM (bits 27 + XCR0).
    let osxsave = (leaf1.ecx and (1'u32 shl 27)) != 0
    if not (avx and fma and avx2 and osxsave): return false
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
    # XCR0: XMM (bit 1) + YMM (bit 2)
    (xcr0 and 0x6'u64) == 0x6'u64
  else:
    false

proc detectCpuIsa*: CpuIsa =
  when defined(nimmlForceScalar):
    isaScalar
  elif defined(nimmlForceAvx2):
    ## Forçage diagnostic : n'active AVX2 que si le matériel le permet.
    if hardwareAvx2Fma(): isaAvx2Fma else: isaScalar
  else:
    if hardwareAvx2Fma(): isaAvx2Fma else: isaScalar

proc cpuIsaName*(isa: CpuIsa): string =
  case isa
  of isaScalar: "scalar"
  of isaAvx2Fma: "avx2+fma"
