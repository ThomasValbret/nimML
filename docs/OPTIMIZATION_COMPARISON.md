# Comparer les optimisations de NimML

L’OmniCard 1519 combine un banc comparatif, les tests portables
(`nimble test -y`), les démos (`nimble demos -y`) et les oracles indépendants
en release, avec vérifications de bornes et sous ASan/UBSan. La fiche est
versionnée sur `omnicards` et cible un commit précis du banc. Elle utilise
Nim 2.4.0, les outils de compilation C du système et des données synthétiques.

Pour exécuter le banc seul depuis le dépôt, avec Nim dans le PATH :

```bash
bash tools/run_optimization_comparison.sh
```

Le script accepte un nombre de répétitions entre 3 et 101 (7 par défaut).
Le rapport `build/optimization-comparison/comparison.jsonl` contient
les échantillons, les médianes, le rapport des temps, l’écart absolu maximal
et les volumes associés aux données de chaque cas. Pour Omnitest, le niveau de
preuve 2 collecte ce fichier et la référence du build. Les données figurent
aussi dans la sortie du test.

| Cas | Comparaison | Contrôle |
| --- | --- | --- |
| GEMM rectangulaire | Scalaire et ISA native à un thread, puis un thread et jusqu’à quatre sur la même ISA | Parité des matrices avec tolérance |
| SGD pondéré | Dense et CSR, densités nominales de 1 % et 20 % | Mêmes états sérialisés et mêmes prédictions |
| Projection linéaire | FP32 et INT8 compact | Borne d’erreur d’arrondi par canal et taille des poids et biais |
| Cache KV | Cache contigu et paginé sur les mêmes sessions | Mêmes tokens et volume du cache inférieur |
| Génération | Sessions sérialisées et groupées avec le même cache paginé | Mêmes tokens et mêmes longueurs |

Les deux variantes alternent après échauffement. Les mesures couvrent une
opération de bout en bout avec allocation de la sortie, ou le prefill et le
décodage ensemble pour la génération. La préparation des entrées, la
conversion en CSR ou INT8 et la vérification des résultats sont hors
chronométrage. Une accélération inférieure à 1 indique un ralentissement.
La parité et les invariants de stockage déterminent le succès du test.
Les temps dépendent de la machine, et le volume indiqué est celui des données
nommées dans le rapport. Le banc signale les comparaisons indisponibles lorsque
le backend natif est scalaire ou que le budget CPU se limite à un thread.
