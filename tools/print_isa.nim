## Affiche l'ISA détectée et métadonnées utiles pour la CI (M8r / AVX-512).
import std/[os, cpuinfo]
import nimml

let isa = activeIsa()
let cache = detectCpuCacheInfo()
echo "nimml_commit=", getEnv("GITHUB_SHA", "local")
echo "nimml_isa=", cpuIsaName(isa)
echo "nimml_avx2=", hardwareAvx2Fma()
echo "nimml_avx512=", hardwareAvx512Fma()
echo "nimml_neon=", hardwareNeon()
echo "nimml_sve=", hardwareSve()
echo "nimml_dotprod=", hardwareDotProd()
echo "nimml_vnni=", hardwareAvx512Vnni()
echo "nimml_bf16=", hardwareAvx512Bf16()
echo "nimml_cache_l1d=", cache.l1Data
echo "nimml_cache_l2=", cache.l2
echo "nimml_cache_l3=", cache.l3
echo "nimml_ncpu=", countProcessors()
echo "nimml_host=", getEnv("RUNNER_OS", "unknown"), "/", getEnv("RUNNER_ARCH", "unknown")
