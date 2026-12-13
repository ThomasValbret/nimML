## Façade OS : sélectionne le module du système hôte.
## Linux : `os/linux.nim`. Hors Linux : repli `os/common.nim` (macOS/Windows en PR suivante).
when defined(linux):
  import ./os/linux
  export linux
else:
  import ./os/common
  export common
