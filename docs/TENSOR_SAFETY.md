# Tensor : API sûre vs experte

NimML expose deux niveaux pour les tenseurs float32. Les kernels internes
gardent un chemin zéro-surcoût ; la validation vit aux frontières publiques.

## API publique (`import nimml`)

- Factories : `zeros`, `empty`, `ones`, `full`, …
- Vues : `reshape`, `transpose`, `slice`, `broadcastTo` — **validées** (span
  buffer, offset, rangs) et **différentiables** si le parent a `requiresGrad`
  et que le tracé est actif (`noGrad` désactive le graphe).
- Erreurs typées : `TensorError` (sous-type de `ValueError`).
- Accès métadonnées en lecture : `t.shape`, `t.strides`, `t.offset`, …
  (getters ; les champs sous-jacents ne sont pas exportés).

```nim
import nimml
var w = full([2, 3], 0.5)
w.requiresGrad = true
let y = sumT(w.transpose)   # vue différentiable
backward(y)
```

## API experte (`import nimml/core/tensor_unsafe`)

Non réexportée par la façade. Pour kernels custom / zero-cost :

- `unsafeTensor(buf, shape, strides, offset)` — aucune validation
- `unsafeReshape` / `unsafeTranspose` / `unsafeSlice` / `unsafeBroadcastTo`
  — vues sans check ni Autograd
- `unsafeBuf`, `unsafeData`, `unsafeBasePtr`, …

**Contrat :** l’appelant garantit que le buffer couvre tous les indices
logiques. Violation = UB (segfault possible). Utiliser l’API publique hors
boucles chaudes.

```nim
import nimml/core/tensor_unsafe
let t = unsafeTensor(newBuffer(4), [2, 2], [2, 1], 0)
let p = unsafeBasePtr(t)
```

## Performance

La validation est O(rang) à la construction de vue uniquement. `basePtr` et
les kernels (`gemm`, elementwise) ne revalident pas. Benches GEMM / MLP / CNN
doivent rester dans le bruit machine après ces changements.
