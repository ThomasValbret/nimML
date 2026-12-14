# ExecutionContext — budgets d'exécution

Distinct de **`LayerCtx`** (état mutable par `forward` sur une couche).  
`ExecutionContext` est un **budget process** : pool de threads, backend ISA,
RNG, arène temporaire, limite mémoire.

## API

```nim
let ctx = newExecutionContext(
  threads = 8,              # 1 appelant + 7 workers ; 1 = séquentiel
  backend = backendAuto,    # ou backendScalar / Avx2 / Avx512 / Neon
  deterministic = true,     # graines + réductions sérialisées
  memoryLimit = 64 * 1024 * 1024,
  seed = 42)

withContext(ctx):
  matmul(C, A, B)
  echo sum(t)

shutdown(ctx)  # joint les workers — pas de fuite de threads
```

API simple (sans `ctx`) : `getDefaultExecutionContext()` singleton,
initialisé de façon thread-safe. `parallelFor*` utilise le pool TLS
(`withContext`) s'il est posé, sinon le pool défaut process.

## Déterminisme

Quand `deterministic = true` :

- graine RNG fixe (ou `seed` explicite)
- `sum` / `dot` / `maxVal` passent en **séquentiel** → résultat indépendant du
  nombre de threads

**Perf** : sur grands tenseurs, le mode déterministe peut perdre le
parallélisme des réductions (ordre de grandeur : bande passante mémoire
séquentielle vs chunks parallèles). Le GEMM reste parallèle (écritures
disjointes par bloc de lignes).

## RNG et checkpoints

- `ctx.rng` : générateur principal du budget
- `rngStream(ctx, id)` : flux **caché** (même `id` → même instance mutable)
- `saveRngState(ctx)` / `loadRngState(ctx, node)` : JSON `nimml-rng-v1`

```json
{
  "format": "nimml-rng-v1",
  "seed": "<uint64 string>",
  "default": { "state": "…", "inc": "…", "spareGauss": 0.0, "hasSpareGauss": false },
  "streams": { "3": { "state": "…", "inc": "…", "spareGauss": 0.0, "hasSpareGauss": false } }
}
```

Helpers bas niveau : `rngToJson` / `rngFromJson` (mêmes champs que `nimml-train-v1`).  
Composant checkpoint prévu : `rng.ctx` → `components/rngs.json`.

## Mémoire

`memoryLimit > 0` active un compteur atomique sur `newBuffer`. Dépassement →
`MemoryLimitError` avec message clair. Les octets sont rendus à la destruction
du buffer.
