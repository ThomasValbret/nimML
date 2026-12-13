# `experimental/` — ML expérimental

Cet espace est réservé aux **méthodes, architectures et règles d’apprentissage de recherche** (approches nouvelles, alternatives à la rétropropagation classique, dynamiques à impulsions, prototypes de labo, etc.).

Ce n’est **pas** :

- un bac à sable pour stabiliser l’API publique ;
- un tiroir pour `configure`, callbacks, métriques, save/load, optimiseurs, kernels ou boucles d’entraînement générales.

Ces briques vivent dans le **cœur** : `nn/`, `train/`, `io/`, `optim/`, `ops/`, `core/`, `backend/`, …

## Conventions

1. **Dépendre du cœur** — importer `nimml/nn`, `nimml/train`, `nimml/core`, etc. Ne pas dupliquer Sequential, `fit`, tenseurs ou checkpoints.
2. **Un sous-module par méthode** — ex. `experimental/ma_methode.nim` ou `experimental/ma_methode/`. Documenter l’hypothèse scientifique en tête de fichier.
3. **Import explicite** — `import nimml/experimental/ma_methode`. Ne pas réexporter automatiquement depuis `nimml/init.nim` tant que la méthode n’est pas qualifiée pour la façade omnibus.
4. **Tests dédiés** — `tests/test_experimental_*.nim` (ou suite nommée), hors chemin critique si encore fragile ; qualifier avant toute promo.
5. **Promotion** — déplacer hors de `experimental/` seulement lorsque la *méthode* quitte le statut recherche (contrats, CI, provenance), pas parce que « l’API est devenue stable ».

## Ajouter une méthode

1. Créer le sous-module sous ce dossier.
2. Réutiliser Layer / Model / Tensor / configure / fit du cœur quand c’est pertinent ; sinon fournir une boucle ou un simulateur *spécifique* à la méthode, toujours appuyé sur `core` / `ops`.
3. Ajouter tests + courte note dans ce README (lien vers le module).
4. Laisser `init.nim` inchangé jusqu’à décision de surface publique.

## Contenu actuel

Aucun module de méthode pour l’instant — uniquement ces conventions.
