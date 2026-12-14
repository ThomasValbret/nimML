## Configuration partagée pour les blocs / kernels SSM (S4D + sélectif).
type
  SsmScanKind* = enum
    sskSequential ## récurrence pas-à-pas (référence + decode)
    sskParallel   ## prefix-scan associatif (train longues séquences)
    sskAuto       ## parallèle si T ≥ seuil et training

  SsmConfig* = object
    d*: int              ## largeur modèle
    nState*: int         ## N — dimension d'état par canal
    expand*: int         ## facteur d'expansion interne (bloc)
    convKernel*: int     ## noyau conv causale courte (impair typ. 3/4)
    dtMin*, dtMax*: float32
    selective*: bool     ## Δ, B, C dépendant de l'entrée
    scan*: SsmScanKind
    parallelThresh*: int ## seuil T pour sskAuto (défaut 64)

proc ssmConfig*(d: int; nState = 16; expand = 2; convKernel = 4;
                dtMin = 1e-3'f32; dtMax = 1e-1'f32; selective = true;
                scan = sskAuto; parallelThresh = 64): SsmConfig =
  doAssert d > 0 and nState > 0 and expand > 0 and convKernel >= 1
  doAssert dtMin > 0 and dtMax >= dtMin
  SsmConfig(d: d, nState: nState, expand: expand, convKernel: convKernel,
            dtMin: dtMin, dtMax: dtMax, selective: selective, scan: scan,
            parallelThresh: parallelThresh)
