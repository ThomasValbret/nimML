## Affiche l'ISA détectée et métadonnées utiles pour la CI (M8r).
import std/[os, cpuinfo]
import nimml

let isa = activeIsa()
echo "nimml_commit=", getEnv("GITHUB_SHA", "local")
echo "nimml_isa=", cpuIsaName(isa)
echo "nimml_ncpu=", countProcessors()
echo "nimml_host=", getEnv("RUNNER_OS", "unknown"), "/", getEnv("RUNNER_ARCH", "unknown")
