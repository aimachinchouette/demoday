# Classification CECRL avec HistGradientBoosting

[English version](README.md)

## Pourquoi j'ai choisi ce modèle

Je voulais créer un modèle capable d'estimer la difficulté de lecture des articles en anglais pour LingoRank. Le modèle prédit l'un des six niveaux du CECRL (CEFR en anglais) : A1, A2, B1, B2, C1 ou C2.

L'un de mes principaux objectifs était d'avoir un modèle assez léger et rapide pour fonctionner sur CPU, sans GPU ni service d'IA payant.

Pendant mes recherches, j'ai testé plusieurs approches : des scores de lisibilité, TF-IDF, des modèles basés sur des caractéristiques linguistiques, des réseaux de neurones, des transformers, des combinaisons de features de phrases et de documents, ainsi que des LLM.

J'ai finalement choisi `M2-D01-histgb-weighted`, un modèle HistGradientBoosting entraîné sur 32 features extraites de documents entiers. Ce n'est pas celui qui a obtenu le meilleur score de validation, mais il m'a donné un meilleur compromis entre la précision sur les articles d'actualité, l'importance des erreurs de prédiction et les ressources nécessaires pour le faire fonctionner.

J'ai gardé le code nécessaire pour reproduire ce modèle dans ce dossier. Le code de mes autres modèles se trouve dans le [dossier experiments](../../experiments/README.fr.md), et les résultats d'origine sont dans MLflow. J'ai séparé les deux dossiers pour que la reproduction du modèle retenu ne nécessite ni PyTorch ni Transformers.

## À quoi sert chaque fichier ?

Si vous voulez simplement utiliser le classifieur actuel dans LingoRank, il n'est pas nécessaire de le réentraîner. Le backend le charge déjà depuis MLflow. Pour comprendre le modèle ou refaire mon entraînement, voici les fichiers à consulter :

| Fichier | Pourquoi je l'ai ajouté |
|---|---|
| `train.py` | Le script principal d'entraînement. Il charge le split d'origine, entraîne le classifieur, calibre les probabilités sur le jeu de validation et enregistre les résultats. Il contient aussi une commande pour récupérer le split d'origine depuis MLflow. |
| `prepare_data.py` | Lit les datasets sources, vérifie les labels et les empreintes des fichiers, repère les doublons et vérifie le split enregistré. J'ai regroupé ici les fonctions utiles de préparation des données pour que ce package puisse fonctionner seul. |
| `linguistic_features.py` | Calcule les 26 features de base à partir du texte, dont la longueur des mots, le nombre estimé de syllabes, le vocabulaire et la ponctuation. |
| `document_features.py` | Ajoute six features sur la longueur des phrases, adapte les scores de lisibilité aux documents entiers et crée le pipeline scikit-learn. |
| `catalogue.json` | Liste les quatre datasets d'origine, les noms de fichiers, les versions, les licences et les empreintes. Il contient les informations sur les datasets, pas les textes eux-mêmes. |
| `frozen_partition.json` | Enregistre le split F2 d'origine, l'empreinte et l'emplacement dans MLflow du fichier complet d'affectation des données. Ce n'est pas le fichier d'affectation lui-même. |
| `requirements.txt` | Liste les bibliothèques Python et leurs versions nécessaires à ce package d'entraînement. |
| `test_histgb.py` | Contient neuf tests sur des exemples de textes et des données synthétiques : features, entraînement, calibration et vérification des données. |
| `__init__.py` | Permet d'utiliser ce dossier comme package Python et d'exécuter les scripts avec `python -m cefr_models.histgb.train`. |
| `.gitattributes` | Indique à Git de ne pas modifier les fins de ligne des deux fichiers JSON de configuration, car cela changerait leurs empreintes. |
| `README.md` / `README.fr.md` | Explique ce que j'ai fait, les résultats et comment refaire l'entraînement, en anglais et en français. |

J'ai gardé cette version du code d'entraînement séparée de mes expériences précédentes. Certaines fonctions de feature engineering et de préparation des données sont donc présentes dans les deux dossiers. Les calculs du modèle retenu sont basés sur le code d'origine, mais le script simplifié regroupe l'entraînement et la calibration dans une seule commande. Il ne refait pas toutes mes recherches et ne publie pas de nouveau modèle.

## 1. Préparation des données

J'ai utilisé quatre datasets en anglais disponibles via UniversalCEFR.

| Dataset | Type de texte | Nombre d'enregistrements | Licence indiquée |
|---|---|---:|---|
| CEFR-SP | Phrases | 10 004 | CC BY-NC-SA 4.0 |
| ReadMe++ | Phrases | 2 822 | CC BY-NC-SA 4.0 |
| ELG-CEFR-EN | Documents | 712 | CC BY-NC 4.0 |
| Cambridge Exams | Documents | 331 | CC BY-NC-SA 4.0 |
| **Total** | | **13 869** | |

### Nettoyage des données

Avant d'entraîner les modèles, j'ai vérifié les datasets pour m'assurer qu'ils utilisaient les mêmes six labels CECRL.

Pour détecter les doublons, j'ai standardisé la façon dont les caractères sont enregistrés (par exemple, deux représentations informatiques différentes de é) et supprimé les différences d'espacement. J'ai conservé les différences entre majuscules et minuscules, sans modifier le texte d'origine utilisé pour l'entraînement.

J'ai supprimé :

- 114 enregistrements avec des labels CECRL intermédiaires ou non standard ;
- 144 copies en double ;
- 2 enregistrements dont les labels étaient contradictoires ;
- 1 enregistrement à cause d'un problème de structure.

Lorsque des textes identiques avaient des labels CECRL différents, j'ai exclu le groupe concerné plutôt que d'essayer de décider quel label était correct.

Il me restait 13 608 enregistrements : 12 821 phrases et 787 documents. J'ai appelé cette version nettoyée du dataset `D01`.

### Split train, validation et test

Je voulais éviter le data leakage entre les trois jeux de données. Un split aléatoire des enregistrements aurait pu placer des textes très similaires ou des extraits d'un même document à la fois dans le train et le test.

Pour limiter ce risque, j'ai regroupé les enregistrements liés en familles. Si deux enregistrements étaient reliés par d'autres enregistrements, ils faisaient partie de la même famille. J'ai aussi regroupé les documents d'une même source dont les titres correspondaient après normalisation. J'ai appelé cette méthode de regroupement `F2`.

J'ai affecté chaque famille entière à un seul jeu de données, avec une seed de 42, puis enregistré le split final avant d'entraîner les modèles.

| Jeu de données | Phrases | Documents | Familles de documents |
|---|---:|---:|---:|
| Train | 7 694 | 471 | 196 |
| Validation | 2 563 | 157 | 61 |
| Test | 2 564 | 159 | 70 |
| **Total** | **12 821** | **787** | **327** |

Pour le modèle retenu, je n'ai utilisé que les 471 documents pour l'entraînement. Les phrases ont servi à d'autres expériences, mais elles sont toujours prises en compte lors des vérifications du split d'origine.

J'ai utilisé les 157 documents de validation pour comparer les modèles et calibrer les probabilités. J'ai gardé les 159 documents de test à part jusqu'à ce que le modèle final soit choisi, figé et que les critères du test soient définis.

### Où trouver les données ?

Je n'ai pas ajouté les datasets bruts au dépôt. `catalogue.json` contient les sources, les versions exactes, les liens de téléchargement, les licences et les empreintes SHA-256 (pour vérifier que les fichiers n'ont pas changé).

Le fichier `frozen_partition.json` décrit le split d'origine. La liste complète des enregistrements et du jeu auquel ils appartiennent est stockée dans MLflow. J'explique plus bas comment la récupérer.

`prepare_data.py` vérifie les fichiers d'origine, applique de nouveau les règles de nettoyage et contrôle le split enregistré, notamment le nombre d'enregistrements et l'absence de familles communes entre les jeux. Il réutilise mon split au lieu d'en créer un nouveau.

Dans mon catalogue, les datasets étaient autorisés pour la recherche académique locale. Avant de les télécharger, de les partager ou de les utiliser pour un autre objectif, il faut vérifier les licences et les conditions des sources, en particulier celles de l'éditeur de Cambridge et les différences dans les informations de licence pour ELG. Le code ne télécharge aucun dataset automatiquement.

## 2. Feature engineering

Au lieu de donner directement le texte brut au modèle sous forme numérique, j'extrais des informations sur chaque document. Par exemple, un article qui contient des phrases plus longues, des mots plus complexes et un vocabulaire plus varié peut être plus difficile à lire.

J'ai utilisé des expressions régulières (regex), des comptages de mots et de petites listes de mots pour calculer les features. Je n'ai donc pas besoin d'un modèle de langue préentraîné pour les extraire.

| Features | Ce qu'elles mesurent |
|---|---|
| `word_count`, `character_count` | Longueur du texte |
| `mean_word_length`, `word_length_std`, `maximum_word_length`, `long_word_ratio` | Longueur moyenne, écart-type et longueur maximale des mots, et proportion de mots d'au moins 7 caractères |
| `syllables_per_word`, `polysyllabic_word_ratio` | Nombre estimé de syllabes par mot et proportion de mots d'au moins 3 syllabes |
| `flesch_reading_ease`, `flesch_kincaid_grade` | Scores de lisibilité calculés à partir de la longueur des phrases et du nombre estimé de syllabes |
| `unique_word_count`, `type_token_ratio`, `hapax_ratio` | Diversité du vocabulaire, dont la proportion de mots qui n'apparaissent qu'une fois |
| `connective_ratio`, `subordinator_ratio`, `pronoun_ratio`, `modal_ratio`, `suffix_ratio` | Utilisation des mots de liaison, des mots introduisant des propositions subordonnées, des pronoms, des verbes modaux et de certaines terminaisons |
| `comma_count`, `semicolon_count`, `colon_count`, `parenthesis_count`, `quotation_count`, `question_mark_count`, `exclamation_mark_count` | Utilisation de la ponctuation |
| `digit_ratio` | Proportion de caractères qui sont des chiffres |
| `sentence_count`, `mean_sentence_words`, `sentence_length_std`, `maximum_sentence_words`, `p90_sentence_words`, `long_sentence_ratio` | Nombre et longueur des phrases, dont le 90e percentile et la proportion de phrases d'au moins 20 mots |

`linguistic_features.py` calcule les 26 features de base. `document_features.py` adapte les scores de lisibilité aux documents entiers et ajoute 6 features sur la longueur des phrases, pour un total de 32 features.

L'ordre des features est fixé dans `DOCUMENT_FEATURES`. Les entrées vides ou les valeurs numériques invalides sont rejetées. Les comptages des mots, des syllabes et des phrases sont des estimations. Ces features donnent donc des indications sur la difficulté d'un texte, mais ne constituent pas une analyse complète de sa grammaire ou de son vocabulaire.

## 3. Les autres modèles que j'ai testés

Je n'ai pas commencé directement avec HistGradientBoosting sur des articles entiers. J'ai testé plusieurs modèles en partant de baselines simples, puis en essayant des approches de plus en plus complexes. Je voulais voir si un modèle plus complexe améliorait suffisamment les prédictions pour justifier les ressources supplémentaires nécessaires.

J'ai utilisé MLflow pour suivre mes expériences. Les codes M0 à M6 correspondent aux différentes étapes du développement des modèles. M7 à M9 correspondent à la comparaison, aux tests de performance, à la calibration et au test final.

### Des scores de lisibilité à la classification des phrases (M0, M1a et M1b)

- **M0 — Lisibilité :** j'ai commencé avec des features de lisibilité et une régression logistique. Cela m'a donné une baseline simple basée sur la longueur des mots, des phrases et le nombre estimé de syllabes. J'ai testé la distribution d'origine des classes et la pondération des classes.
- **M1a — TF-IDF et régression logistique :** je voulais savoir si les mots et les groupes de mots d'une phrase suffisaient pour prédire son niveau. J'ai aussi utilisé ce modèle pour comparer différentes méthodes de nettoyage et d'équilibrage des données d'entraînement. J'ai testé la pondération, l'undersampling, l'oversampling et des contrôles sur la taille du jeu d'entraînement et du vocabulaire. J'ai répété certains runs avec des seeds différentes (42, 43 et 44).
- **M1b — Features linguistiques et HistGradientBoosting :** au lieu de me concentrer sur les mots présents dans la phrase, j'ai utilisé 26 features qui décrivent la phrase elle-même. J'ai testé la distribution d'origine des classes, la pondération et l'oversampling. Je voulais voir si les features que j'avais créées pouvaient être utiles pour la classification CECRL.

Voici quelques résultats enregistrés lors des premières comparaisons sur le jeu de validation des phrases (2 563 phrases). Ce sont des configurations représentatives, et non toutes les combinaisons de nettoyage, d'équilibrage et de seeds que j'ai testées.

| Expérience | Modèle / configuration d'entraînement | Accuracy | Macro F1 |
|---|---|---:|---:|
| M0 | Lisibilité + régression logistique, distribution naturelle | 48.77% | 31.67% |
| M0 | Lisibilité + régression logistique, pondération | 34.49% | 30.88% |
| M1a | TF-IDF + régression logistique, D09 oversampling, seed 42 | 46.86% | 39.92% |
| M1a | TF-IDF + régression logistique, D09 oversampling, seed 44 | — | 39.95% |
| M1b | Features linguistiques + HistGradientBoosting, distribution naturelle | 48.38% | 40.38% |
| M1b | Features linguistiques + HistGradientBoosting, pondération | 42.37% | 38.68% |
| M1b | Features linguistiques + HistGradientBoosting, oversampling | 43.15% | 38.70% |

J'ai constaté que changer l'équilibrage des classes n'améliorait pas toujours les résultats. Par exemple, la pondération des classes a diminué l'accuracy et le macro F1 de M1b par rapport à la distribution d'origine. C'est l'une des raisons pour lesquelles j'ai continué à tester différentes approches, plutôt que de partir du principe qu'un dataset équilibré donnerait toujours un meilleur modèle.

### Des phrases aux documents entiers (M2 et M3)

LingoRank est destiné à classer des articles. Je voulais donc voir si je pouvais obtenir de meilleurs résultats en utilisant les informations de l'ensemble du texte.

- **M2 — Documents entiers :** j'ai ajouté six features sur la longueur des phrases aux 26 features linguistiques d'origine et adapté les calculs de lisibilité aux documents entiers. J'ai testé la régression logistique et HistGradientBoosting, avec et sans pondération des classes.
- **M3a — Prédictions des phrases :** j'ai découpé chaque document en phrases, calculé une probabilité pour chaque niveau CECRL et chaque phrase, puis résumé ces prédictions en 14 features. Un deuxième modèle prédisait ensuite le niveau du document entier.
- **M3b — Combinaison des features de phrases et de documents :** j'ai combiné les 14 features de M3a avec les 32 features de documents de M2. Je voulais voir si la répartition des phrases faciles et difficiles apportait une information utile. Lors de la préparation des prédictions de phrases utilisées pour l'entraînement, j'ai exclu les textes liés du jeu d'entraînement du modèle de phrases pour limiter le data leakage.

### Réseaux de neurones (M4)

J'ai également testé un petit réseau de neurones (MLP) avec PyTorch. Je voulais comparer un réseau de neurones aux modèles de machine learning classiques en utilisant des entrées similaires, plutôt que de modifier à la fois les features et l'algorithme d'apprentissage.

J'ai entraîné trois versions :

- **M4s :** un classifieur de phrases utilisant les features linguistiques, avec la distribution d'origine des classes et avec pondération ;
- **M4a :** un réseau de neurones utilisant les features des documents entiers ;
- **M4b :** un réseau de neurones utilisant les features combinées des phrases et des documents.

Le modèle de phrases a obtenu une accuracy de 48.73% et un macro F1 de 34.71% avec la distribution d'origine des classes. Avec la pondération, il a obtenu une accuracy de 41.40% et un macro F1 de 37.94%. Les résultats sur les documents sont présentés dans le tableau plus bas. Aucun des deux MLP sur les documents n'a dépassé mon meilleur modèle HistGradientBoosting.

### Transformers (M5a, M5b et M5c)

J'ai ensuite voulu comparer les features que j'avais créées moi-même avec celles apprises par un modèle de langue préentraîné. J'ai utilisé DistilBERT et testé trois façons de l'utiliser.

- **M5a — DistilBERT avec poids figés :** j'ai utilisé le modèle préentraîné pour convertir chaque phrase en embedding (un vecteur représentant le texte). Je n'ai pas modifié les poids de DistilBERT et j'ai entraîné un classifieur par régression logistique sur ces embeddings. J'ai comparé les données d'entraînement d'origine (`D01`) avec deux autres versions de nettoyage (`D03a` et `D03b`), avec et sans pondération des classes.
- **M5b — Fine-tuning de DistilBERT :** au lieu de garder les poids préentraînés inchangés, j'ai entraîné le transformer pour la classification CECRL. J'ai exécuté ces expériences sur Kaggle et comparé des configurations avec la distribution naturelle et avec pondération.
- **M5c — Modèle hybride avec transformer :** j'ai utilisé les prédictions du transformer sur les phrases pour créer des features de documents entiers, seules ou combinées aux features de documents d'origine. J'ai testé la régression logistique et HistGradientBoosting comme classifieurs finaux de documents, avec les configurations D01 et D03a. J'ai aussi séparé les familles de textes liés lors de la création des prédictions de phrases utilisées pour l'entraînement.

Voici les principaux résultats de DistilBERT sur le jeu de validation des phrases :

| Expérience | Configuration d'entraînement | Accuracy | Macro F1 |
|---|---|---:|---:|
| M5a | D01, distribution naturelle | 56.85% | 49.87% |
| M5a | D03a, distribution naturelle | 56.73% | 50.29% |
| M5a | D03b, distribution naturelle | 56.46% | 49.86% |
| M5b | D01, distribution naturelle | **61.92%** | 55.16% |
| M5b | D03a, distribution naturelle | 61.84% | 53.15% |
| M5b | D03a, pondération | 58.60% | **57.15%** |

Le fine-tuning a amélioré les résultats de classification des phrases par rapport à l'utilisation d'embeddings avec des poids figés. Le modèle fine-tuné avec pondération a obtenu le meilleur macro F1 de ce tableau, même si son accuracy était inférieure à celle du modèle D01 avec distribution naturelle. C'est un bon exemple de la raison pour laquelle j'ai regardé les deux métriques.

### Comparaison des modèles de documents

Les modèles suivants ont été évalués sur les mêmes 157 documents de validation. Certains utilisent uniquement les documents d'entraînement, alors que d'autres utilisent également les phrases d'entraînement. J'ai gardé le jeu de validation des documents fixe pour comparer les prédictions sur les mêmes textes.

| Expérience | Modèle | Accuracy | Macro F1 |
|---|---|---:|---:|
| Baseline | Prédiction systématique de la classe majoritaire du train | 23.57% | 6.36% |
| M2 | Régression logistique, distribution naturelle | 66.24% | 67.68% |
| M2 | Régression logistique, pondération | 62.42% | 63.62% |
| M2 | HistGradientBoosting, distribution naturelle | 66.88% | 64.85% |
| **M2** | **HistGradientBoosting, pondération (modèle retenu)** | **69.43%** | **70.08%** |
| M3a | Features issues des prédictions de phrases + HistGradientBoosting | 47.13% | 39.24% |
| M3b | Features combinées de phrases et de documents + HistGradientBoosting | 71.97% | 70.52% |
| M4a | Réseau de neurones, features de documents | 54.78% | 55.67% |
| M4b | Réseau de neurones, features combinées | 61.15% | 63.57% |
| M5c | Hybride transformer + HistGradientBoosting pondéré, D01 naturel | 73.89% | 72.45% |
| M5c | Hybride transformer + HistGradientBoosting pondéré, D03a pondéré | **74.52%** | **74.90%** |

Les résultats de M3a m'ont montré que résumer les prédictions des phrases ne suffisait pas. En ajoutant les features de documents dans M3b, j'ai obtenu de bien meilleurs résultats. Le meilleur modèle M5c a amélioré le macro F1 de validation d'environ 4.82 points de pourcentage par rapport à M2, mais il avait également besoin de DistilBERT pour faire ses prédictions.

Je n'ai pas comparé directement les scores de validation sur les phrases avec ceux des documents, car ils mesurent les performances sur différents types de textes. Je n'ai pas non plus utilisé le jeu de test réservé sur tous ces modèles : je l'ai gardé pour le modèle choisi à la fin.

### LLM (M6)

Je voulais aussi voir si je pouvais utiliser un LLM directement pour classer un article, sans entraîner un classifieur séparé. J'ai testé trois petits modèles de type Instruct quantifiés avec un prompt leur demandant de renvoyer un niveau CECRL (classification zero-shot) :

| Modèle testé | Préfixe du run MLflow |
|---|---|
| Qwen2.5 1.5B Instruct | `M6-Qwen2.5-1.5B-Instruct-GGUF-Q4_K_M-zero-shot` |
| SmolLM2 1.7B Instruct | `M6-SmolLM2-1.7B-Instruct-GGUF-Q4_K_M-zero-shot` |
| Qwen3 4B Instruct 2507 | `M6-Qwen_Qwen3-4B-Instruct-2507-GGUF-Q4_K_M-zero-shot` |

La quantification permet de réduire la mémoire nécessaire pour stocker un modèle. Même avec de petits modèles, un LLM a des besoins différents pour l'exécution, et il faut vérifier que sa réponse contient un niveau CECRL valide. J'ai aussi inclus Qwen3 dans les expériences sur les articles d'actualité, avec une baseline qui prédit toujours B2 et l'ancien modèle C2 de LingoRank.

Je n'ai pas inclus les scores numériques des LLM ni ceux de toutes les variantes d'entraînement dans ce README. Les runs correspondants sont disponibles dans l'expérience de recherche MLflow partagée (expérience 5). Un tiret dans un tableau de résultats signifie que je n'ai pas inclus de valeur confirmée pour cette métrique, et non qu'elle était égale à zéro.

### Comment j'ai réduit le choix (M7 à M9)

À ce stade, j'avais trois candidats principaux en apprentissage supervisé pour la classification des articles : M2, M3b et M5c. Je ne voulais pas simplement retenir le modèle avec le meilleur F1 de validation.

J'ai comparé le temps d'inférence, la taille des modèles et la consommation d'énergie estimée sur ma machine (M7 et M7b). J'ai ensuite testé les candidats sur les mêmes 30 anciens articles d'actualité (M8). M2 a classé correctement 17 articles, alors que M3b et M5c en ont chacun classé correctement 14. M2 a aussi fait des erreurs moyennes moins importantes en nombre de niveaux CECRL sur ces articles. C'est un petit échantillon, mais il était plus proche du type de texte que LingoRank doit traiter.

J'ai retenu M2 pour son compromis entre les prédictions sur les articles, l'importance des erreurs et le coût d'exécution. J'ai ensuite calibré ses probabilités (M9a), vérifié le chevauchement entre les articles et les données de développement (M9b), enregistré le modèle final et sa configuration (M9c), puis je l'ai évalué sur le jeu de test réservé (M9d).

### Tester les autres modèles

J'ai inclus le code et les instructions de mes expériences précédentes dans le [dossier experiments](../../experiments/README.fr.md), dont mon [notebook Kaggle](../../experiments/notebooks/M5_distilbert_experiments.ipynb) pour DistilBERT. Les sections suivantes expliquent plus en détail le modèle M2 retenu.

## 4. Entraînement du modèle

J'ai utilisé un Pipeline scikit-learn en deux étapes :

1. `DocumentFeatures` transforme chaque texte en 32 features numériques.
2. `HistGradientBoostingClassifier` apprend à prédire le niveau CECRL.

HistGradientBoosting est un algorithme de boosting basé sur des arbres de décision. Je n'avais pas besoin de mettre les features à l'échelle pour ce modèle. J'ai aussi conservé un ordre fixe pour les documents en utilisant leurs identifiants d'origine.

Les données d'entraînement n'étaient pas réparties de manière égale entre les six classes :

| Niveau CECRL | Documents d'entraînement |
|---|---:|
| A1 | 14 |
| A2 | 77 |
| B1 | 109 |
| B2 | 97 |
| C1 | 94 |
| C2 | 80 |
| **Total** | **471** |

Au lieu de faire de l'oversampling sur les classes minoritaires, j'ai utilisé `class_weight="balanced"` pour donner plus de poids aux exemples des classes moins représentées pendant l'entraînement.

Voici les hyperparamètres que j'ai retenus :

| Paramètre | Valeur |
|---|---|
| `learning_rate` | 0.1 |
| `max_iter` | 100 |
| `max_leaf_nodes` | 15 |
| `min_samples_leaf` | 10 |
| `l2_regularization` | 1.0 |
| `early_stopping` | False |
| `class_weight` | balanced |
| `random_state` | 42 |

## 5. Calibration des probabilités

Le modèle renvoie une probabilité pour chaque niveau CECRL. Je voulais que ces probabilités donnent une idée plus réaliste de la confiance que le modèle pouvait avoir dans ses prédictions.

J'ai comparé les probabilités d'origine, le temperature scaling (calibration par température) et la calibration logistique en utilisant une cross-validation à 5 folds sur le jeu de validation. J'ai gardé les documents liés dans le même fold et essayé de conserver la distribution des classes dans les différents folds.

J'ai choisi le temperature scaling parce qu'il améliorait les probabilités sans changer les niveaux CECRL prédits. Après avoir comparé les méthodes, j'ai calculé la température finale avec les 157 documents de validation. La température était de `1.7156277842013357`.

Pour ceux qui veulent voir le calcul, voici la formule :

```python
softmax(log(clip(p, 1e-12, 1)) / T)
```

Ici, `p` représente les probabilités d'origine des classes et `T` la température. J'ai recherché une température entre 0.05 et 20 en minimisant la log-vraisemblance négative sur l'échelle logarithmique de la température. La classe prédite reste celle qui a la probabilité la plus élevée.

Je n'ai pas utilisé le jeu de test pour la calibration. Je n'ai pas non plus défini de seuil de confiance qui empêcherait automatiquement le modèle de renvoyer une prédiction.

Le script d'entraînement de ce dossier reproduit la méthode de temperature scaling retenue, avec les cinq folds et le calcul final sur le jeu de validation. Il ne refait pas l'expérience de calibration logistique.

## 6. Résultats

Voici les résultats de mes expériences d'origine dans MLflow. Ils ne proviennent pas d'un nouvel entraînement réalisé avec le code de ce dossier.

| Métrique | Validation (157 documents) | Test (159 documents) | Anciens articles d'actualité (30 articles) |
|---|---:|---:|---:|
| Accuracy | 69.43% | 76.73% | 56.67% |
| Balanced accuracy | 71.12% | 76.80% | 65.52% |
| Macro F1 (6 classes) | 70.08% | 76.48% | 40.95% |
| MAE en niveaux CECRL | 0.3694 | 0.2704 | 0.4667 |
| Prédictions à un niveau près | 93.63% | 97.48% | 96.67% |
| Kappa pondéré quadratique | 0.8723 | 0.9066 | 0.5041 |

J'ai utilisé plusieurs métriques parce que l'accuracy seule ne donne pas une image complète des résultats :

- **Accuracy :** pourcentage de prédictions correspondant exactement au niveau attendu.
- **Balanced accuracy :** moyenne du recall des classes présentes dans les labels de référence, pour que les classes majoritaires ne dominent pas le score.
- **Macro F1 :** moyenne des scores F1, en donnant la même importance à chacune des six classes.
- **MAE (Mean Absolute Error) :** nombre moyen de niveaux CECRL entre la prédiction et le niveau attendu. Prédire B2 au lieu de B1 donne une erreur de 1.
- **Prédictions à un niveau près :** pourcentage de prédictions correctes ou à un seul niveau du niveau attendu.
- **Kappa pondéré quadratique :** mesure de l'accord qui tient compte du hasard et pénalise davantage les erreurs importantes.

Pour ce projet, l'importance de l'erreur compte. Par exemple, prédire B1 au lieu de B2 pose moins de problème au lecteur que de prédire A1 au lieu de C2.

### Pourquoi j'ai retenu HistGradientBoosting

J'ai testé les principaux modèles candidats sur la même collection de 30 anciens articles d'actualité, puisque LingoRank est destiné à classer des articles.

| Modèle | Accuracy sur les articles | Macro F1 (niveaux présents dans les labels) | MAE en niveaux CECRL |
|---|---:|---:|---:|
| M2 — HistGradientBoosting (modèle retenu) | 56.67% | 61.43% | 0.4667 |
| M3b — Combinaison des features de phrases et de documents | 46.67% | 54.68% | 0.5667 |
| M5c — Hybride transformer | 46.67% | 55.22% | 0.5667 |

Le meilleur modèle hybride avec transformer a obtenu de meilleurs résultats sur le jeu de validation de développement, mais M2 a mieux fonctionné sur cette collection d'articles et avait besoin de moins de ressources pour fonctionner.

Pour M2, le macro F1 calculé sur les classes CECRL présentes dans les labels de référence des articles était de 61.43%, contre 40.95% en incluant les six classes. Ces deux scores utilisent des calculs différents et ne doivent pas être comparés directement.

J'ai aussi comparé les articles aux données de développement et je n'ai pas détecté de chevauchement de texte avec les vérifications que j'avais choisies. Cependant, 30 articles représentent un petit échantillon, et la manière dont les articles ont été annotés limite aussi les conclusions que je peux tirer de ces résultats.

### Résultats du test final et de la calibration

Le modèle retenu a passé les 14 vérifications que j'avais définies avant d'exécuter le test final et a renvoyé une prédiction pour chaque document de test. Je n'ai pas utilisé ces résultats pour modifier le modèle ou la calibration.

| Métrique de calibration sur le test (plus faible = mieux) | Avant | Après |
|---|---:|---:|
| Log-vraisemblance négative | 0.7738 | 0.7037 |
| Brier score | 0.3794 | 0.3696 |
| Expected calibration error (5 groupes) | 0.0944 | 0.0781 |

Les deux premières métriques mesurent la qualité des probabilités prédites. L'expected calibration error compare la confiance du modèle à la fréquence de ses prédictions correctes. Les trois se sont améliorées, sans modifier les niveaux CECRL prédits.

### Résultats sur les datasets du groupe

Après avoir enregistré mon modèle dans le MLflow partagé, j'ai aussi utilisé le script d'évaluation existant du groupe sur deux de ses jeux de test.

| Dataset | Accuracy | Macro F1 |
|---|---:|---:|
| Basic | 20.20% | 16.79% |
| Near-duplicate filtered | Non disponible dans la sortie console que j'ai enregistrée | 15.21% |

Ces résultats étaient nettement moins bons que mes résultats d'origine sur les documents entiers. La plupart des textes de ces datasets sont courts, alors que j'ai entraîné mon modèle sur des documents entiers. Je pense que la longueur des textes peut expliquer une partie de la différence, mais les différences entre les sources et les labels CECRL peuvent aussi jouer un rôle.

J'ai conservé ces résultats dans MLflow. Je n'ai pas vérifié si les jeux de test du groupe contiennent des textes de mes données d'entraînement d'origine. Je n'utiliserais pas ces seuls résultats pour affirmer que mon modèle est meilleur que les autres modèles du groupe. Il faudrait les comparer sur un même dataset représentatif d'articles.

## 7. Performance et GreenOps

L'un des avantages de ce modèle est qu'il est léger et n'a pas besoin de GPU pour les prédictions.

| Mesure | Résultat |
|---|---:|
| Taille du fichier du classifieur (hors dépendances) | 342 230 octets (environ 334 KiB) |
| Temps moyen de prédiction lors de 3 tests prolongés sur CPU | 7.86 ms par document |
| Débit moyen lors de ces tests CPU | Environ 127 documents/seconde |
| Temps moyen de prédiction sur le jeu de test réservé | 9.93 ms |
| 95e percentile du temps de prédiction sur le jeu de test réservé | 15.34 ms |

Ces valeurs ont été mesurées sur ma machine de test d'origine et peuvent varier selon le matériel et les documents traités.

J'ai utilisé CodeCarbon pour estimer la consommation d'énergie et les émissions de CO2 lors de mes expériences. Les deux évaluations sur les datasets du groupe ont chacune enregistré environ 8.79–8.80 mg d'équivalent CO2. CodeCarbon mesure ou estime l'utilisation des ressources de la machine, pas uniquement l'énergie consommée par ce modèle. Je n'ai pas mesuré la consommation d'énergie des services d'IA distants.

Je n'ai pas inclus tout le système de mesure de l'énergie d'origine dans ce dossier. Les mesures détaillées restent disponibles dans les runs MLflow d'origine.

## 8. Comment reproduire l'entraînement

J'ai utilisé Python 3.11.17. Les dépendances principales et leurs versions sont dans `requirements.txt`. Ce fichier ne contient pas les versions exactes de toutes les dépendances indirectes. Je recommande donc d'utiliser un environnement Python séparé plutôt que de modifier celui du backend du groupe.

### Installer les dépendances et lancer les tests

Depuis `ai/CEFR_classification` dans le dépôt du groupe, avec Python 3.11.17 :

```powershell
python -m pip install -r cefr_models/histgb/requirements.txt
python -m unittest cefr_models.histgb.test_histgb -v
```

### Préparer les données

Récupérez les quatre fichiers JSON d'origine listés dans `catalogue.json`, une fois leur accès et leur utilisation autorisés. Placez-les dans un dossier en dehors de Git. Si vous voulez reproduire mes résultats d'origine, n'utilisez pas les CSV prétraités du groupe ni des versions plus récentes des datasets.

L'exemple suivant utilise PowerShell et conserve les datasets et les résultats d'entraînement en dehors du dépôt. Placez les quatre versions d'origine des fichiers dans `$RawDir` avant l'entraînement.

```powershell
$ResearchDir = Join-Path $env:USERPROFILE 'lingorank-histgb-reproduction'
$RawDir = Join-Path $ResearchDir 'raw'
$Membership = Join-Path $ResearchDir 'membership.json'
New-Item -ItemType Directory -Force -Path $RawDir | Out-Null
```

Récupérez la liste d'origine des enregistrements de chaque jeu dans l'expérience MLflow partagée. Cette commande recherche le fichier correspondant à son empreinte SHA-256 au lieu de se baser sur l'ancien identifiant de run local.

```powershell
python -m cefr_models.histgb.train fetch-membership --tracking-uri http://127.0.0.1:5001 --experiment-id 5 --output "$Membership"
```

Modifiez l'adresse MLflow si nécessaire. Le port par défaut du groupe est 5001, mais j'utilisais le port 5011 sur ma machine.

Si la commande ne trouve pas le fichier, l'artifact d'origine est `partition_audit/membership.json`. Son empreinte SHA-256 attendue est :

```text
1f412904625a61a34da8109a96ebe9289b8ef6effe3ee47477313a831f53a643
```

Récupérez une copie autorisée de ce fichier plutôt que de générer un nouveau split.

### Entraîner et calibrer le modèle

```powershell
python -m cefr_models.histgb.train train --raw-dir "$RawDir" --membership "$Membership" --output "$ResearchDir/m2-reproduction"
```

Le dossier de sortie ne doit pas déjà exister. Le script vérifie les fichiers et le split des données, entraîne le modèle, calcule la calibration et enregistre trois fichiers :

| Fichier de sortie | Contenu |
|---|---|
| `document_model.joblib` | Le pipeline scikit-learn entraîné, avec l'extraction des features et HistGradientBoosting. |
| `temperature_calibrator.json` | La température calculée à partir des documents de validation, l'ordre des classes CECRL et les autres paramètres de calibration. |
| `training_report.json` | Les résultats et les informations nécessaires pour comparer un nouveau run à mon entraînement d'origine. |

Conservez ces fichiers en dehors de Git. Ce sont de nouveaux résultats d'entraînement, pas des fichiers destinés à remplacer le modèle utilisé actuellement par le groupe. Le rapport contient les métriques de validation, les résultats des folds de calibration, les scores par classe, les matrices de confusion, les paramètres, les versions des dépendances et les empreintes des fichiers.

Pour enregistrer aussi les résultats dans MLflow, ajoutez les options suivantes à la commande d'entraînement :

```text
--tracking-uri http://127.0.0.1:5001 --experiment-id 5
```

Cela crée un nouveau run appelé `M2-HistGB-reproduction` sans remplacer les résultats d'origine. Le script enregistre le rapport d'entraînement, les paramètres et les métriques, mais pas le nouveau fichier du modèle. N'ajoutez pas les options MLflow si vous voulez seulement des résultats locaux.

Les scores de validation et la température d'origine sont mes valeurs de référence pour vérifier le modèle reproduit. Le fichier du modèle enregistré n'a pas besoin d'être identique octet par octet, car le nom du package et les versions des bibliothèques peuvent modifier la façon dont le fichier est enregistré.

J'ai exécuté neuf tests automatisés avec des données synthétiques sur ce package d'entraînement simplifié. Je n'ai pas encore refait l'entraînement sur le dataset d'origine complet avec ce package. Le code ne refait pas non plus le test final d'origine ni la procédure séparée de vérification du code source. Ces résultats sont disponibles dans l'historique de recherche. La commande d'entraînement ne permet pas d'accéder au jeu de test réservé.

## 9. MLflow et le projet du groupe

La version du modèle utilisée actuellement par le groupe est :

```text
models:/english-cefr-classifier-histgb/2
```

Le groupe utilise l'alias `champion`, qui pointait vers la version 2 lorsque j'ai préparé cette documentation :

```text
models:/english-cefr-classifier-histgb@champion
```

La version 2 corrige un chemin de fichier spécifique à Windows dans le premier package MLflow. Je n'ai pas réentraîné le modèle ni modifié les features ou la calibration. La version de l'évaluateur reste 1.0.0.

Le fichier d'origine du classifieur a l'empreinte SHA-256 suivante :

```text
25e02e43d3c3d17e11c444f4bacdd5709c36ceb490f652ada2973a264d3bdc43
```

Le modèle enregistré prend en entrée un DataFrame Pandas avec une colonne `text` et renvoie `cefr_level` ainsi que les six colonnes `probability_<level>`.

Le modèle enregistré utilise le package Python `research` d'origine. Le code d'entraînement de ce dossier utilise `cefr_models.histgb`. Un nouveau modèle entraîné avec ce code devra être mis en package et enregistré séparément ; ses fichiers ne doivent pas directement remplacer ceux du modèle enregistré existant. Il n'est pas nécessaire de modifier la factory des modèles du groupe pour utiliser le modèle MLflow actuel.

### Où retrouver mes expériences ?

J'ai transféré 110 runs de recherche d'origine dans l'expérience MLflow partagée `lingorank-cefr-classification` (expérience 5). J'ai aussi créé un run récapitulatif dans l'expérience `CEFR_classification` du groupe (expérience 4), pour que les principaux résultats soient disponibles avec ceux des autres modèles du groupe.

| Expérience | Run | Identifiant du run |
|---|---|---|
| 5 | Entraînement M2 | `05546f192d3f412eacf951fe10e69d30` |
| 5 | Évaluation M8 sur les articles | `5a387cb0f96a48079394704f6bb891ab` |
| 5 | Calibration M9a | `941274f736b84402b229d6ce756687dc` |
| 5 | Calibration M9a sur les articles | `63dc5ff87a3e487393b81cf245bd30ee` |
| 5 | Test final M9d | `7f27f626b4104678ad09903c23aa3358` |
| 5 | Publication version 2 | `df2eac7136c446859fb5613a52beb25b` |
| 4 | Récapitulatif final des recherches | `aff5c63295644767a27eb0358536bf18` |
| 4 | Évaluation Basic du groupe | `6e9fb3a3b1bc48569a55b69c06b0b706` |
| 4 | Évaluation Near-duplicate filtered du groupe | `c830e5e63f6e46c7b75431f81ca48928` |

Les runs MLflow d'origine contiennent aussi plus d'informations sur les autres modèles que j'ai testés, la préparation des données, les vérifications du test final et le GreenOps. Le [README des expériences](../../experiments/README.fr.md) explique comment refaire les autres approches. Ce package simplifié se concentre sur la reproduction de la méthode d'entraînement retenue.

## 10. Limites et améliorations possibles

Le modèle estime la difficulté de lecture d'un texte. Il n'évalue pas le niveau réel d'anglais d'une personne.

J'aimerais le tester sur un ensemble plus large d'articles d'actualité, mais aussi sur des textes courts et des articles adaptés à différents niveaux CECRL. Les résultats sur les datasets du groupe montrent que le modèle n'est pas aussi performant sur tous les types de textes.

Même avec la calibration, le modèle peut être confiant dans une prédiction incorrecte, notamment sur des textes très différents de ses données d'entraînement. Enfin, les résultats du test et l'alias `champion` ne remplacent pas les vérifications nécessaires avant une utilisation en production, dont la vérification des licences des datasets.
