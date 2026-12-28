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

## Broadcast invariants (lot 77)

`broadcastShapes` rejects negative or incompatible dimensions with
`TensorError`, including on the public binary-operator path. Singleton
axes can expand to zero length; a zero-length axis cannot expand to a
nonzero length except by matching an input singleton on the other side.

`unbroadcast(g, target)` is only defined when broadcasting `target` to
`g.shape` is legal: the target rank must not exceed the gradient rank,
and each aligned target axis must equal the corresponding gradient axis
or be one. Validation precedes materialization and output allocation.
Empty gradient reductions produce zeros where the target is nonempty.
The same-shape fast path and accumulation order are preserved.

The previous reduction accepted incompatible target dimensions and could
write outside the allocated result (including a nil pointer for a zero
axis) or silently produce invalid values. The existing
[test_tensor_safety](../tests/test_tensor_safety.nim) suite now exercises
invalid and valid cases in FP32 and FP64, scalar and strided views. These
are regression tests to be qualified on the PR head, not new measured
performance or locally executed test results.
