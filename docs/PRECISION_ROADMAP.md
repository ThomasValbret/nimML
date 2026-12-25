# NimML — feuille de route multiprécision CPU-first (lots 44 à 58)

**Décision de Quentin, 24 décembre 2026 :** généraliser FP16, BF16, FP32
et FP64, rendre le stockage, le calcul et l'accumulation configurables
indépendamment, puis choisir la précision par opération de façon adaptative.
L'optimisation CPU (x86-64 et AArch64) est un objectif de premier rang, pas
un backend secondaire. Garder l'exécution autonome en Nim/C sans dépendance
Python ni GPU obligatoire. Python/PyTorch/NumPy servent uniquement aux
oracles et benchmarks de développement.

**Statut :** plan approuvé ; lot 43 fusionné et campagne 1533 réussie.
Lot 44 : [PR #131 fusionnée](https://github.com/ThomasValbret/nimML/pull/131),
CI verte ; campagne 1534 en cours au démarrage du lot 45.
Lot 45 : [conversions directes et réductions typées](PRECISION_PRIMITIVES.md)
livrées pour qualification. Les lots 46+ restent des objectifs. Les numéros ci-dessous
sont des unités d'intégration proposées, ajustables à la taille et aux preuves.
Le [plan historique](ROADMAP.md) lots 42–50 contient des objectifs encore
pertinents (HF/tokenizer, quantification compacte, KV/génération,
GGUF/ONNX, données et ergonomie, release). Ils ne sont pas annulés :
le chemin critique multiprécision les précède ou les débloque ; leur fournir
ensuite des numéros libres sans écraser les reçus 42/43 déjà délivrés.

## 1. Point de départ vérifié

Source main [95054d9](https://github.com/ThomasValbret/nimML/commit/95054d95b6ae2eff1456d8ce3351456c5d666880).

- `core/tensor.nim` : `TensorOf[T]`, alias publics Tensor/F32 (FP32),
  TensorF64, TensorF16 et TensorBF16 ; vues alignées génériques. Le setter
  requiresGrad refuse actuellement les types autres que FP32 ; les opérations
  de construction et de planification de graphe dans `core/autograd.nim`
  sont aussi typées Tensor historiquement FP32.
- `core/float16.nim` : conversions arrondi-nearest-even via FP32,
  sous-normaux et zéros signés ; examiner notamment le double arrondi lors
  d'une conversion directe idéale FP64 → FP16/BF16.
- `ops/mixed_matmul.nim` : lecture compacte de FP16/BF16 sans expansion
  FP32 complète ; noyau scalaire, résultat et accumulation FP32.
- `ops/gemm.nim`, `ops/simd.nim`, `backend/dispatch.nim` : noyaux
  historiques Scalar/FP32, GEMM bloqué et pool, choix runtime AVX2/FMA,
  AVX-512, NEON ou scalaire. Les capacités AVX-512 BF16 ou ARM n'impliquent
  pas qu'un noyau FP16/BF16 performant ait été implémenté ou qualifié.
  Voir [contrat ISA](BACKEND_ISA.md) et [lot 39](MIXED_PRECISION.md).
- `nn/parameter.nim`, `nn/layer.nim`, `optim/optimizer.nim` :
  identités/gradients/moments/paramètres majoritairement Tensor FP32 ; respecter
  la propriété unique des paramètres et le partage de poids.
- `nn/layers/normalization.nim` : epsilon FP32 et sommes Scalar ; bon
  candidat pour première accumulation élargie et normalisation résistante
  aux annulations. Ne pas présumer que toutes les opérations doivent être
  promues en FP64.
- Certains algorithmes classiques utilisent déjà TensorF64 et/ou des
  accumulateurs double, sans constituer un entraînement NN FP64 complet.

Lot 43, [PR #130](https://github.com/ThomasValbret/nimML/pull/130),
[CI PyTorch réussie](https://github.com/ThomasValbret/nimML/actions/runs/51598446919)
sur head `0e3a8d4c23596c98fa2e519491af8f1a24b32ef4` :
référence indépendante NumPy FP64 ; 960 valeurs uniques PyTorch FP32,
5 340 observations NimML FP32 (50 variantes), 1 081 plus proches pour NimML,
611 pour Torch, 3 648 égales ; erreur absolue maximale 1,907e-6 NimML,
1,892e-7 Torch FP32. P95 ULP hors chiffres proches de zéro : 4 NimML,
10 Torch sur leurs populations respectives. Ces observations répétées
ne sont pas statistiquement indépendantes ; elles ne prouvent pas la
supériorité globale de NimML. Le CI général est encore en cours au relevé ;
la carte 1533 n'a pas encore livré de résultats au moment du plan.
Le lot 42 a validé le cache d'objets C, pas un speedup sur une vraie charge ML.

## 2. Contrat architectural commun

### 2.1 Type statique dedans, sélection dynamique à la frontière

Garder le cœur monomorphisé avec `TensorOf[T]`, kernels génériques
et spécialisations ISA ; conserver les alias et signatures FP32 historiques.
Ne pas changer globalement `Scalar`, ni imposer un flag de compilation
`-d:use64` : plusieurs précisions doivent coexister dans un même processus.
Ne pas créer une deuxième bibliothèque ou dupliquer tous les modèles.
Ne pas utiliser de dispatch dynamique à chaque élément ; l'éventuel
tenseur type-erased/taggé, modèle hétérogène ou registre d'opérations reste
à la frontière des kernels, type-checké et validé avant la boucle chaude.
Les modèles homogènes entièrement typés doivent garder une voie directe.

Distinguer :
1. le type physique des opérandes (poids/activations/entrée) et du résultat ;
2. le type du calcul, notamment l'arrondi du produit ;
3. le type de l'accumulation intermédiaire ;
4. les types du gradient accumulé, des poids maîtres et états optimiseur.

Exemple : F32 stockage/calcul produit F32/accumulation F64 ≠ produit F64
sur opérandes F32 convertis puis accumulation F64. Les deux contrats sont
utiles mais différents ; ne pas leur donner le même nom. FMA fusionné peut
également changer l'arrondi. F32→F64→F32 ne transforme pas les données
initialement quantifiées en données double précision ; un vrai chemin
FP64 reçoit et conserve ses entrées FP64.

### 2.2 Politique explicite et déterministe

Interface cible (noms indicatifs, **non implémentés** ; adapter après audit
des types et fonctions publics) :

```nim
type
  PrecisionMode = enum legacyF32, fixed, safeAuto, adaptiveCpu
  PrecisionSpec = object
    inputs: seq[DType]       # types de stockage effectifs des opérandes
    output, compute, accumulate: DType
  PrecisionPolicy = object
    mode: PrecisionMode
    allowed: set[DType]
    defaultSpec: PrecisionSpec
    # Overrides par ID d'opération, classe de couche, modèle/contexte.
    # Budgets validés (erreur, mémoire, travail, threads, latence cible).
    # Contrats distincts master/grad/moments, règle de fallback, déterminisme.
```

- Priorité : contrat de sécurité/capacité → override d'une opération →
  override d'une couche → politique du modèle ou contexte → profil public.
  Une contrainte de sécurité incompatible avec un override fixed strict est
  une erreur explicite, pas une permission de dégrader la précision.
- Profils proposés : legacyF32 (défaut conservé), fixedF64 (FP64 de bout en
  bout pour les opérations certifiées), F32+Acc64, mixedF16+Acc32,
  mixedBF16+Acc32, safeAuto, adaptiveCpu. Presets configurables, pas des
  familles séparées. Exposer capability/coverage et erreurs d'incompatibilité.
- Un contrat fixe n'autorise aucun downcast implicite ; un mode safe peut
  promouvoir selon ses règles explicites ; adaptiveCpu choisit dans les
  candidats autorisés, sous contraintes de précision et de ressources.
  Politique de repli configurable : refuser, ou choisir un kernel équivalent
  (p. ex. scalaire) / précision plus haute autorisée. Rendre le repli visible.
- Compatibilité : tous les exemples historiques F32 doivent fonctionner
  sans nouvelle configuration ; aucune modification d'un type d'index,
  masque booléen, format quantifié INT4/INT8 par effet de bord.
- Politique immutable par contexte/session et par plan de forward.
  Capturer le choix effectif dans LayerCtx/Autograd/checkpoint : le backward
  et la recomputation réutilisent les décisions, y compris casts, ISA,
  RNG et ordre de réduction requis. Pas de changement global concurrent,
  pas de gradient ou moment réalloué/arrondi silencieusement.
- Poids partagés : un propriétaire, une accumulation canonique, un update
  par propriétaire et un état optimiseur stable, y compris des consommateurs
  qui requièrent des formats différents ; snapshots/caches versionnés.
- Données non finies : sémantique IEEE et comportement explicite par
  opération ; diagnostic overflow/underflow/cancellation. Une promotion
  décidée après une opération destructive ne répare pas les données perdues.

### 2.3 Choix adaptatif par opération

Un planificateur reçoit contrat de l'operation, formes, strides/alignement,
tailles, distribution/range des opérandes si disponibles, phases entraînement/
inférence, caractéristiques CPU/ISA vérifiées par OS et CPU, mémoire/caches,
budget de threads, disponibilité workspace, objectif erreur/latence/mémoire.
Il filtre d'abord les candidats réellement supportés par le backend.

- Registre par opération : kernel, préconditions, types physiques et de
  calcul, lois d'arrondi, allocation/scratch, complexité, mutations et
  support backward. Réductions, softmax, normalisations et solveurs ont des
  stratégies stables spécifiques (somme pairwise/compensée, Welford, log-sum-exp,
  échelle/centrage, accumulation F64 si utile). Ne pas assimiler stabilité
  d'un algorithme à la seule largeur du nombre.
- Au départ règles explicites et coûts analytiques (bytes, FLOPs, longueur
  de réduction, conditionnement/range et conversion) ; seuils calibrés sur
  des mesures, non sur l'identité du jeu de test. Puis étendre par petites
  calibrations à budget limité, sur données temporaires sans effets de bord.
- Critère d'erreur configurable (atol + rtol*|ref|, ULP, norme ou erreur
  spécifique à l'opération). Séparer une borne démontrable ou une vérification
  réelle d'un indicateur heuristique. L'absence de borne suffisante déclenche
  une promotion, un contrôle référentiel payé dans le budget ou un refus
  en mode strict. Aucune promesse de garantir l'erreur générale d'un modèle
  à partir de quelques échantillons ; suivre qualité de bout en bout.
- Sélection : minimiser un coût (temps, RAM, énergie si mesurable)
  parmi des candidats satisfaisant les contraintes. Les budgets mémoire/work
  sont contrôlables ; la latence murale d'un OS partagé n'est qu'une cible
  observée sauf environnement temps réel. En cas d'impossibilité, retour
  structuré ; ne pas réduire précision en douce pour tenir un budget.
- Pilotage : plan stable pour une signature et une plage de données ;
  hystérésis/cooldown pour éviter les oscillations, promotion rapide lors
  de risque numérique, démotion uniquement autorisée après observations
  suffisantes ; recalibrage borné et jamais au milieu d'un step non rejouable.
  Pas de double update, de double consommation RNG ou d'effet externe
  lors d'un essai. Un plan reproductible est enregistrable/rejouable.
- Cache de plans/candidats : CPU/OS/ISA, version kernels et compilateur/
  options sémantiques, disposition, taille, budget threads, policy/version,
  régime d'entrée, training/inference ; invalidation lors des changements.
  Un cache de décision n'est ni un cache de résultat numérique ni une
  preuve de PASS. Coût de planification explicite, pas de mesure à chaque
  élément ni de benchmark caché en boucle de production.
- Trace optionnelle par opération : ID, types demandés/effectifs,
  kernel/ISA, motif, promotions/refus/replis, borne estimée/mesurée et
  nature de l'estimation, mémoire/scratch et temps observés, coût calibration,
  identifiant décision. Résumé agrégé sans copie systématique des modèles.

## 3. Lots d'intégration et critères de sortie

Chaque lot est une PR autonome (ou sous-lots si nécessaire), 1 campagne
ciblée minimum lorsque du code est livré. Gates historiques conservés,
caches de compilation réutilisés, pas de relance des tests déjà validés
sur le même SHA et le même contrat. Les seuils de performance ne viennent
pas de mesures uniques en runners partagés ; établir les baselines avant
de fixer des budgets de non-régression. Ne pas promouvoir une fonctionnalité
sur un simple passage de tests.

| Lot | Livraison | Critère de sortie / dépendance |
|---|---|---|
| 44 | Contrat PrecisionSpec/Policy + registre de capacités + baseline CPU/numérique. | 43 qualifié ; validation configuration, coexistence F32/F64, unsupported/strict, aucun effet sur chemin legacy ; profils CPU et tailles fixés, tests ciblés. |
| 45 | Conversions et primitives génériques F64/F32/half ; réductions sûres. | RNE/ties, zéros signés, subnormaux, NaN/Inf, conversions directes F64→half ou précision intermédiaire explicitement documentée ; somme/dot/moments/logsumexp, oracle haute précision, strides, alias, 1/N threads. |
| 46 | GEMM/GEMV dense et stridé FP64 ; F32 stockage+Acc64, produit F32 vs F64 distingué. | Scalaire d'abord, formes/tails/M=1, transposition, accumulate-into, pas de full-copy cachée ; vérification indépendante des valeurs et gradients analytiques, temps/RSS/workspace F32 vs F64. |
| 47 | Noyaux F64 CPU natifs : blocage/cache, SIMD x86 AVX2/AVX-512 et ARM NEON. | Dispatcher fail-safe ; vérifier ISA réellement exécutée, repli sur machine sans extension, exactitude par contrat FMA/réduction ; perf contre scalaire et FP32 historique sur chaque ISA disponible ; F64 Linux x86/AArch64. |
| 48 | GEMM/GEMV compacts FP16/BF16 efficaces sur CPU. | FP32 accumulateur, kernels conversion vectorisée + packing par tuile, natif FP16/BF16 si capacité réelle et sémantique qualifiée ; pas de décompression pleine taille systématique, comparer prix de conversion, débit et mémoire au FP32 ; choisir FP32 si half est plus lent. |
| 49 | Autograd typé F64 et règles de cast différentiable. | Même API legacy, graphes F64 et F32 coexistants, casts explicites/pas d'arrondi silencieux, vues, branches, gradients, contexte et scheduler sûr ; gradient checking en précision supérieure et oracle PyTorch F64, stress et bornes. |
| 50 | Parameters/optimiseurs multi-dtype, masters et gradients indépendants. | SGD/AdamW d'abord, puis RMSProp et autres états ; tied/frozen, moments typés, accumulation 1 batch vs micro-batches, loss scaling/overflow atomique, aucune double mise à jour ; reprise et validation de type. |
| 51 | Verticale NN FP64 : Dense/activation/LayerNorm/BatchNorm/pertes. | Forward/backward manuel et Autograd, paramètres et pertes F64 sans transit F32, accumulation F64 optionnelle de F32, MLP entraînée quelques steps et comparaison FP32/F64 à PyTorch ; attention constante/cancellation et cas extrêmes. |
| 52 | Attention, softmax stable, normalisations et cache KV typés. | MHA/GQA/MQA, dense/online/cas masqués, cache par dtype, backward et checkpoint fidèle ; preuve gradient, coût O(T) workspace en chemin online, perf prefill/décodage sur CPU. |
| 53 | Graphe, planification mémoire, sérialisation/checkpoints multiprécision. | Graphe hétérogène sans duplications inutiles, types effectifs/replay, état RNG, paramètres partagés, versions packing, sauvegarde transactionnelle, lecture historique FP32 et rejet sûr des types inconnus. |
| 54 | Extension architecturale par familles, avec sous-lots si nécessaire (Conv/RNN, Transformer, SSM/MoE/VAE, pertes/embeddings). | Matrice de couverture par couche et phase ; pas de bascule globale tant qu'une voie n'est pas couverte ; parité gradients et résultat pour modèles représentatifs, un fallback F32 visible n'est pas un modèle strict FP64. |
| 55 | Résolveur configurable par opération/couche/contexte et safeAuto déterministe. | Priorités, limites, refus/repli, choix explicites et reçus ; tests mêmes données sur politiques différentes, coût du dispatch hors boucle chaude, contraintes de mémoire et de type. |
| 56 | Calibration et adaptiveCpu : sélection mesurée, promotion/démotion contrôlées. | Plan stable rejouable, budgets et hystérésis, tests non-finis/range/conditionnement/change-shape, rollback sans effets sur entraînement, évaluation unseen, comparer à fixedF32/F64/mixed. |
| 57 | Optimisation CPU end-to-end : packing réutilisable/versionné, fusion légale, GEMV decode, tuilage M/N, scheduling parcimonieux. | Mesures isolées et charges représentatives, scaling threads conditionnel, pas de surabonnement, allocations et copies comptées, strict et adaptive comparés sur la même machine ; valider cache/ISA/fusion à précision identique. |
| 58 | Qualification, documentation et stabilité publique. | CPU x86/ARM + scalar/bounds/sanitize/pool, comparatifs PyTorch strict F32/F64 et mixed contractuel, ML classique + NN/LM représentatifs, mémoire/débit/qualité, matrice capacités et limitations, migration API et checkpoints. |

Les lots 47 et 48 peuvent avancer sur des noyaux indépendants après 46 ;
la branche publique reste séquentielle lorsque des contrats changent. Lot 51
est le premier jalon FP64 entraînable complet pour un petit MLP ;
lot 54 ne présume pas la couverture générale de toutes les architectures.
Les extensions HF, quantification entière, génération et IO suivent les
contrats 52–53, sans obligation d'attendre tous les lots si indépendantes.

### Lot 44 — cahier de recette prêt pour implémentation

- Inventorier capacités actuelles par opération, type d'entrée/sortie/acc,
  architecture CPU, forward/backward ; état supporté, fallback, non testé,
  non supporté. Privilégier des symboles existants dans core/dtype,
  backend/cpu_features et ExecutionContext ; ne pas ajouter un second dispatcher.
- Introduire représentation de contrats validée, immuable, configuration
  additive et requête de capacité ; tests de precedence, types incompatibles,
  overflow budgets/invalidants, stockages index/bool non assimilés à flottants,
  erreur explicite quand le chemin demandé n'existe pas.
- Tests ciblés `tests/test_precision_policy.nim` (nom proposé) et suite
  historique `tests/test_mixed_precision.nim`, plus sentinelles tensor/ISA
  et neural reference. Exécuter profils release, bounds, sanitizer, portable
  scalar et ISA native mesurée ; intégrer au catalogue sans supprimer de cas.
- Nouveau `tools/bench_precision_cpu.nim` (nom proposé) ou extension du
  harness CPU existant : dtypes/support réels, formes prédéfinies, trace
  coût CPU/temps mural/mémoire, mesures cold et warm séparées de la compilation.
  Aucune prétention de speedup ou de FP64 full stack dans 44 ; conserver
  échantillons bruts et résultats indépendants.
- Campagne suivante à numéro libre après 1533, pin du commit exact de
  lot 44, uniquement tests liés/contrats affectés, preuves niveau 3. Ne
  publier aucune fiche pointant sur une branche mouvante ou code absent.

## 4. Protocole scientifique et optimisation CPU

- Oracles : NumPy/PyTorch FP32 **et** FP64, mêmes entrées, calcul/arrondi,
  états, seed, hyperparamètres, layout et nombre de threads. Pour la
  qualification FP64, une référence FP64 seule n'est pas suffisante :
  calcul analytique exact (rationnels/entiers quand possible), math.fsum,
  Decimal/mpmath haute précision indépendant sur petits cas ; documents et
  fixtures figés. Conserver tolérances historiques et tests de lot 43.
  Pour mixed, décrire les points de rounding, distinguer STE contractuel
  de native autocast, désactiver comparaisons non équivalentes. Pas d'ULP
  FP32 sur un résultat FP64 ; calculer ULP selon le format et traiter
  séparément les références quasi nulles.
- Corpus : plusieurs seeds et tailles, données réalistes et stress
  cancellation, grands/petits nombres, sous-normaux, NaNs/infinis, matrices
  mal conditionnées, distributions dynamiquement variables, tailles
  atypiques/tails, strides/transposés/vues, batch 1, micro-batches et
  grandes matrices, séquences courtes/longues. Réserver cas unseen avant
  calibration. Mesurer erreur des sorties ET des gradients/updates puis
  perte/convergence/perplexité sur tâches, pas seulement noyaux isolés.
- ISA et portabilité : vérifier les capacités précises (OS/XCR0 + CPUID
  x86, HWCAP/plateforme ARM) séparément de AVX2/FMA/AVX-512F/NEON.
  F16C n'accélère que les conversions, AVX-512 FP16/BF16 et extensions
  ARM FP16/BF16 doivent être détectées distinctement et testées si présentes ;
  compiler spécifiques dans TU isolées, baseline exécutable sans ces ISA.
  Ne pas inventer disponibilité matérielle ; marquer « non mesuré ».
- Réduire bande passante : tuilage cache-aware suivant L1/L2/L3, groupes
  de blocs et conversion pack par panneau plutôt que tenseur complet ;
  GEMV/GEMM pour decode M=1 et prefill, boucles hot typées, fusion sous
  contrat d'arrondi, pas de fast-math global par défaut.
- Optimiser threading : réutiliser pool/ExecutionContext, limiter threads
  à budget, coupler M/N/batch/têtes selon taille et coût, éviter nested
  parallel oversubscription, allocations par travailleur bornées, ordre de
  réduction fixe dans le mode déterministe. Ne pas multiplier les threads
  si charge trop petite ou saturée en bande passante.
- Benchmarks sur AMD64 VPS réel et ARM64 (runner et Chromebook si
  disponible), comparer 1/2/4/8 threads dans la limite CPU allouée.
  Hardware/ISA, cache, OS, compiler/flags, versions, exact SHA, fréquences/
  affinité si disponible, threads torch/BLAS et Nim strictement explicités.
  Mesures hors compilation/initialisation, warmup séparé, répéter et
  alterner ordre, p50/p95/dispersion ; signaler CPU contention. GFLOP/s,
  temps CPU/mural, tokens/s, écarts de qualité, mémoire pic RSS et
  allocations/taille workspace/KV plus poids/activations/grad/moments,
  copies et conversions, hit rate décision et packing. Un test froid de
  ccache n'est pas un benchmark runtime.
- Budget CI : contrats et tests courts en PR, sharder ARM et réutiliser
  toolchain/cache déjà implémentés, campagne Omnitest plus large et
  comparatifs perf séparés. Pas de SLA artificiel de vitesse en CI partagée.
  Publier échecs/manquants et retester uniquement échoués au même SHA ;
  changement code/policy/ISA exige ses nouveaux résultats.
- Gate de promotion : aucun changement legacy FP32 non expliqué,
  respect des assertions indépendantes et de la sémantique dtype ; pas
  de simple seuil de supériorité global. Mesurer le front de Pareto
  erreur/latence/RAM. Une politique adaptiveCpu ne devient recommandée
  par défaut que si elle est validée sur charges indépendantes x86/ARM
  et qu'elle améliore le compromis à objectifs égaux. Jusque-là elle
  est opt-in, le FP32 historique demeure le défaut.

## 5. Sources et état du travail

- [Lot 43 et protocole](NEURAL_REFERENCE.md) ; résultats CI exact SHA ci-dessus.
- [Lots 1531 et 1532, preuve de reprise](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T134352-3c7d1873b6f15d0c/report.md).
- [Audit historique Notion](https://app.notion.com/p/43670f92670b81169316f573f71c906a) : contexte CPU-first, pas une description autoritative de main actuel.
- [API et dispatch backend](BACKEND_ISA.md), [stockage/mixed](MIXED_PRECISION.md), [CI](CI_WORKFLOW.md).
- Les objectifs de publication, le téléchargement/import de vrais modèles,
  quantification entière, interop et release restent dans ROADMAP.md ;
  ne pas annoncer un support « full dtype » sans matrice de preuves.

Lot 43 clôturé : [PR #130 fusionnée](https://github.com/ThomasValbret/nimML/pull/130),
[CI générale réussie](https://github.com/ThomasValbret/nimML/actions/runs/51598446883),
[campagne 1533 réussie, 4/4](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T140204-338dd26e45c7da23/report.md).
Le lot 44 part du merge `89ba0465c14ec3d397662d9715f4ce35bb01b054`.
Ne pas relancer 1533 : ses preuves restent valides pour son SHA.

## 6. Priorité ajoutée par Quentin — bas niveau CPU, 24 décembre 2026

- Exploiter les instructions spécifiques à chaque microarchitecture lorsque
  le gain est démontré : AVX2/FMA, AVX-512, F16C (conversion seulement),
  AVX-512 FP16/BF16 ; AArch64 NEON/FP16/BF16, puis SVE/SVE2 si disponibles.
  Autres ISA seulement avec matériel, compilateur et tests dédiés. CPUID +
  XCR0 ou HWCAP/OS avant invocation. Un ISA disponible n'est pas forcément
  le plus rapide (taille, fréquence, bande passante, largeur vectorielle).
- Privilégier un noyau scalaire exact puis intrinsèques C ou Nim dans des
  unités de traduction isolées, inspecter l'assembleur produit ; écrire des
  microkernels ASM dédiés lorsque le compilateur n'atteint pas le débit
  mesuré. Respect ABI, préservation des registres, alignement, recouvrements,
  tails, NaN/Inf/sous-normaux, état FP et ordre d'accumulation. Pas
  d'assembleur gratuit, pas de `-march=native` global pour le binaire
  portable. L'opération choisit le noyau avant les boucles. Ne pas supposer
  qu'une instruction BF16 dot-product respecte tout contrat d'arrondi.
- Pilotage précis de la mémoire : stockage compact, scratch par worker
  réutilisable avec plafond et propriété explicite, panneaux packés
  réutilisés tant que la version du poids ne change pas, copies et
  conversions par bloc, choix de tuiles L1/L2/L3 (fallback conservateur si
  cache non détecté), éviter remise à zéro redondante, aligner les buffers
  et éviter le false sharing. Affinité/NUMA et huge pages uniquement
  quand la topologie, l'usage et les mesures les justifient.
- Lots 45–48 : mesurer séparément conversion, lecture/écriture, calcul,
  accumulation, packing, coût du dispatch. Noyaux F64 scalar→SIMD puis
  compact FP16/BF16 réellement vectorisés ; conserver des voies distinctes
  pour accumulation élargie et produit élargi, comparer FMA/non-FMA
  sous contrat. Lot 57 : compléter par profils cache/threads/scratch
  et charges bout en bout. Mesurer aussi la taille du binaire,
  la compilation et les compteurs CPU/cache si disponibles sans privilège.
- Aucun gain de vitesse ne sera déclaré sans comparatif même hôte, mêmes
  données, précision contractuelle, formes et nombre de threads. Reporter
  dispersion, erreurs, allocation et chemin réellement exécuté. Priorité
  à la robustesse CPU et à la finesse mémoire, pas à l'usage d'ASM pour
  lui-même.

### Lot 46 — implémentation

- [GEMM/GEMV typés et contrat d'écriture](PRECISION_MATMUL.md) : produit
  F32/F64 arrondi séparément, accumulation F32/F64 compensée, sortie
  F32/F64, strides directs, sortie réutilisable sans scratch. Chemins
  historiques GEMM FP32/compact conservés, autograd typé non livré.
- Oracle entier exact, cas adverses et gradients analytiques, quatre
  profils locaux, 210 mesures CPU. La référence scalaire est lente face
  au GEMM FP32 vectorisé : ne pas la présenter comme une accélération.
  Cible lot 47 : microkernels F64/mixed, sélection ISA fiable, tuilage et
  mesure du compromis erreur/latence/mémoire sous contrats identiques.


### Lot 47 — native ordered contraction

- 1535 [9/9](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T180738-63c6b7de815b2afb/report.md)
  et 1536 [7/7](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T180738-35ef30e9dbdf1352/report.md)
  qualifiés à leurs SHA exacts. Aucune relance.
- [Contractions SIMD ordonnées](PRECISION_MATMUL.md) : F64 et F32
  avec accumulation/sortie F64 ; produit F32 et produit élargi distincts.
  Dispatch CPU fail-safe, cache tiles fixes et vectorisation indépendante
  des cellules, aucun changement de l'ordre K ou copie pleine taille,
  repli scalaire des tails et exceptions. Tests de parité bit à bit
  et noyau scalaire conservé. ARM à confirmer en CI ; la calibration
  des seuils/tuiles, multithreading et packing restent des lots ultérieurs.
- Lot 48 : conversion compacte vectorisée par bloc FP16/BF16,
  accumulation FP32, même méthodologie de mesure et contrôle des
  allocations. Ne pas promouvoir les halfs sans gain mesuré.

### Lot 48 — compact conversion and FP32 accumulation

- Compact FP16/BF16/F32 CPU GEMM/GEMV: F16C guarded independently,
  portable vector widening fallback, NEON baseline, 4×64 stack panels,
  fixed-K order and no full expansion. Ordinary and explicitly compensated
  FP32 accumulation remain distinct. FP16/BF16 storage selection unchanged.
- 1537 [7/7 passed at exact lot-47 SHA](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261225T050821-9c2e914319bd4357/report.md),
  66.345 seconds of attempts, no retries. VPS warm medians (64×128×64,
  FP64 compensated into, same contract): scalar 5.116 ms, AVX2 0.201 ms,
  AVX-512 0.248 ms. 728 raw samples, no universal ISA winner. Exact-source
  compact tests and matched-contract benchmarks are carried by the next card.
- Next: use actual CPU measurements to choose small/large shape and ISA
  thresholds; extend compact storage to widened FP64 products/accumulation
  without changing the existing explicit arithmetic contracts.

### Lot 49 — FP64 autograd and explicit floating cast edges

- [1538: 8/8 at exact lot-48 SHA](https://github.com/ThomasValbret/Omnitest/blob/27dee12cc0811df9db1fbe137dd48dc26d72d223/runs/run-20261225T052321-f6beaceb7ba2eabb/report.md),
  131.308 s cumulative attempts, no retries. 720 samples, zero dyadic
  oracle error; native Dense forward/dX/dW parity. VPS 128×256×128,
  ordinary FP32 accumulation: FP16 scalar 19.505 ms vs AVX2 0.497 ms;
  BF16 6.238 vs 0.489 ms. Legacy F32 AVX-512 0.228 ms (other contract).
  Do not auto-demote; eventual ISA/precision calibration remains lot 56.
- [Typed autograd contract](AUTOGRAD64.md): true FP64 values and adjoints,
  explicit castTracked FP32↔FP64 edges, FP64 elementwise, reductions and
  existing ordered GEMM/GEMV, typed views; shared graph order with
  deterministic serial commits for FP64/mixed. Historical F32 ordered
  parallel scheduler retained. First order only, no in-place mutation
  during tracing, no FP64 optimizer yet.
- Next lot 50: typed Parameters and optimizer state/masters, ownership,
  atomic loss-scaling/overflow and persistence.

### Lot 50 — typed ownership and optimizer

- [1539: 8/8 at exact lot-49 SHA](https://github.com/ThomasValbret/Omnitest/blob/526b0104af667ab2d158ef3ddc15f40fd6e756a8/runs/run-20261225T061743-8bdbb57a2b5bec77/report.md),
  110.155 s cumulative attempts, no retries. Identical proof on release,
  bounds, sanitizer and scalar: 4292 values, max absolute error
  3.552713678800501e-15. CI and PyTorch FP64 comparison green.
- [Typed optimizer](TYPED_OPTIMIZER.md): independent storage, master,
  gradient, state and compute types; SGD/AdamW, unique owners, explicit
  microbatch/loss-scale divisor, global nonfinite/overflow preflight,
  constant-scratch commit, bit-exact standalone snapshot/restore.
  Legacy FP32 path unchanged. Typed fit/model integration, automatic scaler
  coordination, and portable binary streaming checkpoint still outstanding.
- Next: propagate these typed owners into training/layers and per-operation
  precision policies, with explicit incompatibility/fallback diagnostics
  and memory-constrained mixed training. Qualify native ISA optimizer paths
  after measuring the scalar contract.

### Lot 51A — strict typed MLP training

- [1540: 6/6 at exact lot-50 SHA](https://github.com/ThomasValbret/Omnitest/blob/72efd26384a92ef9362148f230727944e27d1b04/runs/run-20261225T065150-a005b9a85129fb26/report.md),
  97.965 s cumulative attempts, no retries. Identical proof on four profiles;
  64 configurations per optimizer, 360 oracle/dyadic comparisons, max
  absolute error 2.220446049250313e-16. CI 44 jobs green including ARM.
- [Typed MLP](TYPED_MLP.md) is the strict F32/F64 Dense/activation/MSE
  vertical (manual and true Autograd, SGD/AdamW). Synchronous scoped immutable
  owner reads without copied weights; tied contributions staged once per
  owner, atomic gradient commit on finite preflight, retained public cloning
  API, actual all-dtype counted tensor allocation telemetry. Old F32-only
  buffer counter unchanged; optimizer allocation assertions corrected.
- Reference CI now checks actual FP32/F64 PyTorch trajectories and matched
  CPU timings on the same runner, not only existing neural fixtures.
  Local qualification uses independent Decimal75, all four profiles.
- Next 51B: LayerNorm/BatchNorm, stable logits/softmax-crossentropy,
  typed policies, running statistics, numeric cancellation/variance
  adversaries; measure optimizer scalar bottleneck and specialize if
  supported by same-contract timings. No automatic dtype demotion.

## Lot 51-CPU — regroupement des optimisations 51C/51D

Un seul lot CPU (demande de Quentin) indépendant des nouvelles fonctions
51B : spécialisation homogène SGD/AdamW et tuilage SIMD strict FP32/64 avec
parallélisme par cellules complètes, sans changement du contrat de précision.
Voir [contrat, tests et comparaison avant/après](TYPED_CPU_OPTIMIZATION.md).
Les traces d'entraînement 51A restent bit-identiques ; les chemins mixtes,
compacts, petits et scalaires de référence sont conservés. Comparaison réelle
sur même hôte à la source 51A : jusqu'à 3,23x sur le temps complet des formes
mesurées et 33,14x sur le step FP32, pas de prétention à une supériorité
universelle face à PyTorch. Validation native ARM et nouveau comparatif torch
à la CI. 51B reste ensuite normalisations/pertes stables ; poursuivre la
qualification des formes réelles, contre le même contrat numérique.
