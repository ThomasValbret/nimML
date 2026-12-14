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

- graine RNG fixe (ou `seed` explicite) + `rngStream(ctx, id)` pour flux isolés
- `sum` / `dot` / `maxVal` passent en **séquentiel** → résultat indépendant du
  nombre de threads

**Perf** : sur grands tenseurs, le mode déterministe peut perdre le
parallélisme des réductions (ordre de grandeur : bande passante mémoire
séquentielle vs chunks parallèles). Le GEMM reste parallèle (écritures
disjointes par bloc de lignes).

## Mémoire

`memoryLimit > 0` active un compteur atomique sur `newBuffer`. Dépassement →
`MemoryLimitError` avec message clair. Les octets sont rendus à la destruction
du buffer.
