# Checkpoints d’entraînement (`nimml-ckpt-v2`)

Format versionné, écriture atomique, validation avant mutation, reprise
déterministe des états stateful.

## Disposition

Un chemin `path` (souvent `*.safetensors`) publie un répertoire voisin
`path.nimmlckpt/` :

```
<path>.nimmlckpt/
  MANIFEST.json
  weights.safetensors      # params + buffers (BN runningMean/Var)
  optimizer.safetensors    # moments Adam/… (clés m.{i} / v.{i} legacy)
  components/
    rngs.json              # ExecutionContext (nimml-rng-v1), id rng.ctx
    dataloader.json        # époque, batchIndex, indices, RNG shuffle
```

Publication : staging `.tmp-*` → `fsync` → rename atomique. En cas d’échec
mid-write, l’ancien répertoire (ou `.old`) reste valide.

## API

```nim
saveModel(m, path)                 # poids (+ buffers) + ckpt v2 weights-only
loadModel(m, path)                 # modèle déjà construit
loadModel(path): Model             # rebuild depuis architectureDesc

saveTrainState(m, opt, path,
  epoch = 0, sched = nil, rng = nil,
  execCtx = nil, dl = nil, batchIndex = 0)

loadTrainState(m, opt, path,
  sched = nil, rng = nil,
  execCtx = nil, dl = nil): int    # retourne l’époque
```

`rng` = PCG process (`globalRng` / arg) stocké dans `MANIFEST.train.rng`.
`execCtx` = snapshot `saveRngState` → `components/rngs.json`.
`dl` = état DataLoader (shuffle / indices / `cursor`).

## Reprise déterministe

Profil recommandé :

- `newExecutionContext(threads = 1, deterministic = true, seed = …)`
- `prefetchDepth = 0` sur le DataLoader
- seed globale fixe si dropout (consomme `globalRng`)

Contrat testé : `Train(N+M) == Restore(Save(Train(N))) + Train(M)` bit-à-bit
sur MLP (+ BN/dropout), TinyVisionCnn, GRU (`sequenceClassifier`), petit LM.

Reprise mid-époque : sauvegarder `dl` + `batchIndex` (= prochain batch),
recharger, **ne pas** rappeler `prepareEpoch` avant d’avoir fini l’époque
courante. Si `accumSteps > 1`, reprendre sur une **frontière
d’accumulation** (les grads micro-lot ne sont pas dans le checkpoint).

## Validation de la reprise

Les états PCG32 et les flux de contexte sont décodés avant leur
modification. Le DataLoader exige une permutation complète des indices,
un curseur entre 0 et le nombre de batches inclus, et un état RNG valide.
Les moments de l'optimiseur doivent correspondre aux formes et aux
slots propriétaires du modèle (les deux moments Adam doivent être présents
ensemble). Une reprise d'entraînement exige le fichier optimiseur, même
si celui-ci ne contient aucun moment. En cas d'échec pendant l'application,
le rollback restaure également les hyperparamètres de l'optimiseur.

Les sauvegardes doivent toujours être réalisées à une frontière
d'accumulation, hors utilisation concurrente des RNG ou du DataLoader.

## Clés tenseurs

Aujourd’hui : clés legacy `layer{i}.p{j}` et buffers `layer{i}.runningMean` /
`runningVar` (chemins imbriqués pour NormAct / TinyVision).

Après merge Parameter (`stableKey`) : bascule prévue vers `layers.<i>.W` /
`layers.<i>.b` comme clé primaire du manifeste (PR dédiée).

## Migration v1

Absence de `MANIFEST.json` → lecture des sidecars
`*.meta.json` / `*.train.json` / `*.opt.safetensors`. Pas de buffers BN, un
seul RNG, pas d’empreintes strictes.

## Voir aussi

- `docs/EXECUTION_CONTEXT.md` — `nimml-rng-v1`, `saveRngState` / `loadRngState`
- `docs/PARAMETER.md` — contrat `stableKey` (quand disponible)
