# Quantification — réversible vs inférence compacte

Documentation en français. Deux opérations distinctes : la quantification
**réversible** (expérimentation) et la conversion **définitive** en modèle
d’inférence compact (économie mémoire réelle). Ne pas confondre les deux.

## 1. Quantification réversible

API :

| Procédure | Rôle |
|-----------|------|
| `quantizeReversible(m, bits=8)` | Overlays QuantLinear sur attn / FFN / tête LM |
| `dequantizeRestore(m)` | Retire les overlays ; poids F32 inchangés |
| `quantizeAttentionReversible` / `dequantizeAttentionRestore` | Idem, une attention |
| `quantizeFeedForwardReversible` / `dequantizeFeedForwardRestore` | Idem, un FFN |
| `quantizedLinear` / `quantizedDense` | Construit un `QuantLinearLayer` depuis SeqLinear / Dense |

Alias historiques (compat) : `enableLanguageModelQuant` /
`disableLanguageModelQuant` (et variantes Attention / FFN).

### Comportement

- Crée des projections INT4/INT8 **par canal de sortie** (scales + biais F32).
- Les poids Float32 d’origine **et** leurs gradients restent alloués.
- Le forward d’évaluation utilise les overlays ; `training = true` est refusé
  tant qu’un overlay est actif.
- `dequantizeRestore` permet de reprendre l’entraînement sur les poids F32.

### Coût mémoire (réversible)

Pour les projections linéaires d’un LM :

```
total ≈ stockage_F32 + stockage_quant
```

avec `stockage_quant ≈ codes (+ packedI8 INT8) + scales + biais`.

Le ratio `reversibleQuantMemoryOverheadRatio(m)` est **> 1** : la voie
réversible **augmente** la mémoire des projections (typiquement ≈ +25 % en
INT8, davantage si `codes` et `packedI8` coexistent). Ce n’est **pas** une
économie. Utiliser `languageModelFloatLinearStorageBytes`,
`languageModelQuantStorageBytes`, `languageModelProjectionStorageBytes`.

## 2. Conversion définitive (`freezeForInference`)

API :

| Procédure | Rôle |
|-----------|------|
| `freezeForInference(m, bits=8, opt=nil)` | Quantifie si besoin, libère F32/grads des projections, `resetState(opt)` |
| `toCompactInference` | Alias |
| `freezeAttentionForInference` / `freezeFeedForwardForInference` | Couches isolées |
| `freezeDenseForInference` / `freezeModelDensesForInference` | Dense → QuantLinear dans un Sequential |
| `languageModelIsCompact` | Flag après freeze |
| `compactInferenceWeightRatio(m, floatBaseline)` | quant / F32 de référence |

### Comportement

- Libère les poids F32 des projections quantifiées, leurs gradients, les
  états d’optimiseur passés en argument, et les caches d’entraînement.
- Ne conserve que packed INT8 (ou codes INT4), scales, biais. Les
  embeddings / normes restent F32.
- Flag `m.compactInference = true` ; pas de retour à l’entraînement :
  backward / `training=true` / `dequantizeRestore` →
  `"compact inference model: training/backward unavailable"`.
- Réduction attendue ≈ **4×** sur le stockage des poids INT8 des projections
  quand `inF` est grand (`compactInferenceWeightRatio` ≲ 0.30 ; ex. d=64
  → ≈0.27). Sur de tout petits modèles les scales/biais pèsent plus. Grads et
  moments d’optimiseur à zéro.
- Sortie d’inférence **identique** à l’overlay réversible (mêmes codes/scales).

## 3. Tolérances numériques

- Couche unique : borne analytique de quantification
  `0.5 * (max|W_j|/qmax) * Σ|x|` (voir `tests/test_transformer_io.nim`).
- LM empilé (tiny) : `maxAbsDiff < 2.0` entre forward F32 et INT8
  (`tests/test_lm_inference.nim`). Après freeze, la sortie doit être
  **identique** à celle de l’overlay réversible (mêmes codes/scales).

## 4. Sérialisation compacte

Format parallèle `nimml-compact-v1` (`saveCompactInference` /
`loadCompactInference`) — hors bande des checkpoints d’entraînement
`nimml-ckpt-v2`. Pas de moments d’optimiseur.
