# Mes autres expériences de classification CECRL

[English version](README.md)

J'ai testé plusieurs modèles avant de choisir HistGradientBoosting pour LingoRank. J'ai gardé ce code dans un dossier `experiments` séparé pour que ceux qui veulent refaire les expériences puissent le faire sans ajouter PyTorch, Transformers ou les outils de recherche à l'application principale.

Il s'agit du code de recherche d'origine de mon dépôt d'entraînement, avec quelques modifications pour pouvoir lire le split d'origine et les fichiers de nettoyage dans l'expérience MLflow partagée du groupe. J'ai conservé l'extraction des features, l'entraînement et les calculs de validation. Les scripts utilisent le nom de package `research`. Il faut donc les exécuter depuis `ai/CEFR_classification/experiments` dans le dépôt du groupe. Ils sont séparés du package d'entraînement simplifié `histgb` et ne remplacent ni les modèles du groupe ni le modèle associé à l'alias `champion`.

## Ce que contient le dossier

| Expérience | Script | Ce que j'ai testé |
|---|---|---|
| M0 | `research/sentence_baseline.py` | Scores de lisibilité + régression logistique |
| M1a | Même script | TF-IDF + régression logistique, nettoyage et équilibrage des classes |
| M1b | Même script | Features linguistiques + HistGradientBoosting |
| M2 | `research/document_baseline.py` | Régression logistique et HistGradientBoosting sur des documents entiers |
| M3a / M3b | Même script | Prédictions de phrases et combinaison des features de phrases et de documents |
| M4s | `research/sentence_baseline.py` | MLP avec PyTorch sur des phrases |
| M4a / M4b | `research/document_baseline.py` | MLP avec PyTorch sur les features de documents et les features combinées |
| M5a | `research/transformer_baseline.py` / [notebook Kaggle](notebooks/M5_distilbert_experiments.ipynb) | DistilBERT avec poids figés + régression logistique |
| M5b | [Notebook Kaggle](notebooks/M5_distilbert_experiments.ipynb) | Fine-tuning de DistilBERT |
| M5c | [Notebook Kaggle](notebooks/M5_distilbert_experiments.ipynb) et `research/transformer_document.py` | Prédictions du transformer sur des phrases, avec ou sans les features de documents |
| M6 | `research/llm_evaluator.py` | Classification zero-shot avec des LLM locaux, sans entraînement |

J'ai aussi inclus les fonctions de chargement et de vérification des datasets nécessaires à ces expériences, ainsi que le code que j'ai utilisé pour exporter les phrases de développement pour mes recherches à distance dans un environnement privé. M5c nécessite les modèles de phrases que j'ai entraînés séparément en excluant les familles de documents concernées. J'ai inclus mon notebook Kaggle d'origine, nettoyé et accompagné d'explications, pour les étapes d'entraînement des modèles de phrases de M5a, M5b et M5c.

## Par où commencer ?

- Pour entraîner uniquement le modèle HistGradientBoosting final avec sa calibration, consultez le [README de HistGradientBoosting](../cefr_models/histgb/README.fr.md).
- Pour comparer les modèles précédents avec le même split de développement, suivez les instructions d'installation et les commandes des modèles classiques ci-dessous.
- Pour refaire mes expériences DistilBERT, suivez la section sur les transformers et ouvrez le [notebook Kaggle](notebooks/M5_distilbert_experiments.ipynb).
- Pour consulter les résultats de mes expériences d'origine sans rien exécuter, ouvrez `lingorank-cefr-classification` (expérience 5) sur le serveur MLflow partagé. Les noms des runs M0 à M6 correspondent aux approches décrites ici.

Aucun fichier de ce dossier n'est nécessaire pour faire fonctionner le backend. Entraîner ou évaluer un autre modèle ne le rend pas automatiquement actif dans l'application du groupe.

## À quoi servent les fichiers ?

J'ai conservé le nom du package `research` et la structure d'origine des modules pour que les imports continuent de fonctionner. Il n'est pas nécessaire d'exécuter chaque fichier directement. Certains contiennent des fonctions utilisées par plusieurs expériences.

### Code des modèles et de l'entraînement

| Fichier (dans `research/`) | À quoi je l'utilise |
|---|---|
| `sentence_baseline.py` | Lance M0, M1a, M1b et M4s. Sélectionne les features, la méthode d'équilibrage et le classifieur, l'entraîne et calcule les scores de validation. |
| `document_baseline.py` | Lance M2, M3a, M3b, M4a et M4b. Permet de choisir l'algorithme et d'utiliser les features de documents, les prédictions de phrases ou les deux. |
| `linguistic_features.py` | Compte les mots, estime le nombre de syllabes et calcule d'autres features de base du texte. |
| `document_features.py` | Crée les features des documents entiers et le pipeline de classification des documents. |
| `hybrid_features.py` | Transforme les probabilités des phrases en features de documents. Il entraîne des modèles de phrases en excluant les familles de documents concernées pour éviter le data leakage dans les features. |
| `neural_classifier.py` | Implémente mon petit réseau de neurones PyTorch (MLP) sous forme de classifieur utilisable par les scripts d'entraînement. |
| `transformer_features.py` | Charge le checkpoint préentraîné de DistilBERT et crée des embeddings sans modifier ses poids. |
| `transformer_audit.py` | Vérifie la longueur des textes après tokenisation avant d'entraîner les modèles transformers. |
| `transformer_baseline.py` | Entraîne le classifieur M5a avec les embeddings de DistilBERT dont les poids sont figés. |
| `transformer_document.py` | Entraîne et évalue les classifieurs de documents M5c à partir des modèles de phrases préparés dans le notebook, avec ou sans les features de documents. |
| `llm_evaluator.py` | Envoie un prompt de classification CECRL à un LLM local et compare les réponses aux labels de validation (M6). Il n'entraîne pas le LLM. |

### Code de préparation des données (`research/datasets/`)

| Fichier | À quoi je l'utilise |
|---|---|
| `catalogue.json` | Enregistre les sources, les fichiers exacts des datasets, les licences et les empreintes des fichiers. |
| `frozen_partition.json` | Enregistre le split d'origine que j'ai utilisé et indique comment vérifier le fichier d'affectation des données. |
| `loader.py` | Charge les fichiers JSON d'origine et vérifie qu'ils correspondent au catalogue. |
| `schema.py` | Convertit les enregistrements des sources dans un format commun, avec un identifiant, le texte, le niveau CECRL et d'autres informations. |
| `normalization.py` | Standardise les comparaisons de textes et repère les textes identiques ou dont les labels sont contradictoires. |
| `audit.py` | Résume les datasets d'origine, leurs labels, les longueurs des textes et les doublons (D00). |
| `fuzzy.py` | Repère les phrases potentiellement très similaires pour les examiner ensuite. |
| `fuzzy_audit.py` | Exécute et enregistre les vérifications des textes presque identiques (D02). |
| `families.py` | Regroupe les enregistrements liés en familles pour les garder ensemble lors du split. |
| `title_audit.py` | Compare les regroupements basés sur le contenu avec ceux qui utilisent aussi les titres de documents correspondants. |
| `partitioning.py` | Contient l'algorithme de split par familles, qui essaie de conserver la distribution des niveaux CECRL entre les jeux de données. |
| `partition_audit.py` | Crée et examine différents splits possibles et contient une fonction pour lire leurs artifacts MLflow. |
| `frozen.py` | Charge le split existant, vérifie les empreintes et l'affectation des données, puis donne aux scripts d'entraînement accès aux données de développement. |
| `balancing.py` | Implémente les différentes façons dont j'ai modifié la distribution des classes d'entraînement, dont la pondération, l'oversampling et l'undersampling. |
| `__init__.py` | Définit le package de préparation des données. |

Les scripts de préparation des données permettent de comprendre comment j'ai préparé les datasets. Pour refaire mes entraînements, utilisez **le split d'origine enregistré et les fichiers de nettoyage** au lieu de relancer les scripts de split. Ce dossier ne contient pas tous les scripts d'origine de vérification des données ou de test final. Les fichiers de résultats enregistrés restent nécessaires.

### Outils communs aux expériences

| Fichier | À quoi je l'utilise |
|---|---|
| `research/replay.py` | Retrouve les runs d'origine du split et du nettoyage dans le MLflow du groupe, même si leurs identifiants ont changé lors du transfert. Il ne fait que lire ces runs sources. |
| `research/tracking.py` | Enregistre dans MLflow les informations Git, les versions des dépendances, les empreintes des fichiers d'entrée et les détails des runs. |
| `research/runner.py` | Fournit les fonctions communes aux expériences et mesure les différentes étapes d'un run. |
| `research/greenops.py` | Utilise CodeCarbon pour estimer la consommation d'énergie et les émissions. |
| `research/export_documents.py` | Crée des fichiers locaux de documents d'entraînement et de validation pour M5c et M6. |
| `research/remote/export_development.py` | Exporte les phrases de développement et les fichiers descriptifs pour l'entraînement à distance dans un environnement privé, sans le jeu de test réservé. |
| `research/environment-snapshot.json` | Enregistre les bibliothèques Python installées dans mon environnement de recherche d'origine. |
| `research/__init__.py`, `research/remote/__init__.py` | Définissent les packages Python utilisés dans les imports. |
| `requirements.txt` | Liste les principales dépendances Python. |
| `requirements-transformers.txt` | Liste les dépendances supplémentaires des expériences avec les transformers. PyTorch s'installe séparément selon la machine utilisée. |
| `.gitattributes` | Conserve les fins de ligne d'origine du catalogue des datasets et du fichier du split figé pour que leurs empreintes restent valides. |
| `.gitignore` | Évite d'ajouter à Git le bytecode Python, les dossiers de cache et l'environnement `.venv` local. Les autres résultats doivent être enregistrés en dehors du dépôt. |
| `notebooks/M5_distilbert_experiments.ipynb` | Mon notebook Kaggle nettoyé, qui contient M5a, M5b, la partie de M5c consacrée aux modèles de phrases et l'export MLflow local. |
| `README.md` / `README.fr.md` | Ce guide, en anglais et en français. |

## Installation

J'ai utilisé Python 3.11.17. Je recommande un environnement séparé pour ces expériences. `requirements.txt` contient les dépendances principales ; `research/environment-snapshot.json` contient les versions de mon environnement de recherche. Ce fichier n'est pas un lockfile complet et portable. PyTorch est facultatif pour les modèles classiques, mais nécessaire pour M4 et M5. Installez la version CPU ou CUDA adaptée à votre machine. La version de PyTorch que j'avais enregistrée était 2.15.0. Pour M5, installez aussi `requirements-transformers.txt`.

Exemple avec PowerShell (depuis la racine du dépôt du groupe) :

```powershell
Set-Location ai/CEFR_classification/experiments
conda create -n lingorank-experiments python=3.11.17 -y
conda activate lingorank-experiments
python -m pip install -r requirements.txt
```

Si vous avez déjà un environnement de recherche compatible, utilisez-le plutôt. Pour M4, installez PyTorch ; pour M5, après avoir installé PyTorch :

```powershell
python -m pip install -r requirements-transformers.txt
```

Les scripts d'entraînement vérifient que l'état du dépôt Git est propre (pas de modifications non enregistrées), pour que je puisse associer chaque run MLflow au code utilisé. Cette vérification concerne tout le dépôt du groupe, et pas seulement ce dossier. Avant de lancer une expérience suivie dans MLflow, faites un commit de vos modifications et gardez les fichiers locaux sans rapport avec les expériences en dehors de Git ou ignorez-les localement. Il n'est pas nécessaire de créer un dépôt Git séparé ni un autre dépôt distant.

Gardez les données brutes, les checkpoints et tous les résultats d'entraînement en dehors de ce dossier de code source. Le catalogue et le fichier du split d'origine ont conservé leur contenu exact ; ne les reformatez pas et ne modifiez pas leurs fins de ligne. Faites un commit de toute modification du code avant de relancer une expérience suivie dans MLflow.

## Récupérer les données d'origine

J'ai utilisé quatre versions précises des datasets au format JSON. Consultez `research/datasets/catalogue.json` pour les noms de fichiers, les versions, les conditions d'accès et les empreintes. Récupérez des copies autorisées de ces fichiers. Je n'ai inclus aucun dataset de textes dans ce dossier. En particulier, ne mettez pas ces fichiers ou leurs exports sur un dépôt public ou un service d'entraînement à distance sans vérifier les licences et les conditions d'accès des sources.

Les scripts utilisent le même split F2 train/validation figé que le modèle retenu. Ils ne s'entraînent pas sur le jeu de test réservé. D03a et D03b modifient uniquement les données d'entraînement. Le fichier d'affectation d'origine et les fichiers de nettoyage sont dans l'expérience de recherche MLflow partagée.

Définissez les chemins et l'adresse MLflow source (le port local habituel du groupe est 5001 ; remplacez-le par 5011 si vous utilisez ce port) :

```powershell
$env:LINGORANK_RESEARCH_ROOT = Join-Path $env:USERPROFILE 'lingorank-other-experiments-data'
$RawDir = Join-Path $env:LINGORANK_RESEARCH_ROOT 'raw'
New-Item -ItemType Directory -Force -Path $RawDir | Out-Null
$env:LINGORANK_SOURCE_TRACKING_URI = 'http://127.0.0.1:5001'
$env:LINGORANK_SOURCE_EXPERIMENT_ID = '5'
```

Placez les quatre fichiers d'origine dans `$RawDir`. Vérifiez que les runs sources peuvent être retrouvés :

```powershell
python -m research.replay
```

J'utilisais à l'origine des identifiants de runs différents sur mon propre serveur MLflow. Le script recherche le run terminé du split figé et le run de nettoyage des données d'entraînement D03, vérifie l'empreinte du fichier d'affectation et conserve les identifiants d'origine des runs parents pour les vérifications existantes. Il ne modifie pas ces runs. S'il y a plusieurs candidats, indiquez les bons identifiants importés dans `LINGORANK_PARTITION_RUN_ID` et `LINGORANK_CLEANING_RUN_ID`. Ce sont les identifiants réels de l'expérience partagée, pas les anciens identifiants locaux. L'empreinte de l'artifact du split doit correspondre à `1f412904625a61a34da8109a96ebe9289b8ef6effe3ee47477313a831f53a643`. Le run de nettoyage d'origine s'appelait `D03-training-cleaning-variants` et faisait référence au split `4b5625fa6e89498b9925ab12ebdd30a2`.

## Enregistrer les nouvelles expériences séparément

Je recommande d'enregistrer d'abord les nouveaux résultats sur votre propre serveur MLflow. Par exemple, depuis un autre terminal avec l'environnement de recherche activé, créez un dossier de données local et lancez un serveur :

```powershell
$RunDir = Join-Path $env:USERPROFILE 'lingorank-other-experiments-data'
New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Set-Location $RunDir
mlflow server --backend-store-uri sqlite:///replay.db --host 127.0.0.1 --port 5002
```

Dans le terminal d'entraînement d'origine (toujours dans le dossier `experiments`) :

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5002'
```

Les nouveaux runs suivis dans MLflow utilisent l'expérience `lingorank-cefr-reproduction`. L'adresse MLflow source est indépendante de l'adresse utilisée pour enregistrer les résultats. Si le groupe est d'accord et que les conditions d'utilisation des datasets le permettent, vous pouvez aussi utiliser le serveur partagé pour les nouveaux résultats ; le nom de l'expérience reste séparé. Cela n'enregistre aucun modèle dans le registre et ne change pas le champion. Les scripts d'entraînement des modèles classiques et des réseaux de neurones enregistrent les métriques, les paramètres, les prédictions, les rapports et les fichiers des modèles entraînés sur le serveur choisi. Vérifiez les autorisations de partage des datasets et des artifacts avant d'utiliser un serveur partagé. Le script de documents M5c écrit des rapports locaux au lieu d'enregistrer directement des runs dans MLflow. Le pays utilisé à l'origine dans CodeCarbon est la France et les mesures sont des estimations au niveau de la machine.

## Lancer les modèles classiques et les réseaux de neurones

Ces commandes utilisent les options d'origine. Vous pouvez essayer différents algorithmes ou méthodes d'équilibrage ; `--help` affiche les options. Commencez par une seule expérience, pas toutes en même temps.

```powershell
# M0 - readability baseline
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation readability --balancing natural
# M1a - TF-IDF, oversampling
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation tfidf --balancing oversample --seed 42
# M1b - linguistic features
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation linguistic --balancing natural
# M2 - logistic regression on documents
python -m research.document_baseline --raw-dir "$RawDir" --algorithm logistic --balancing weighted --mode document
# M2 - my selected classifier before calibration
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode document
# M3a - sentence predictions only
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode sentence
# M3b - combined features
python -m research.document_baseline --raw-dir "$RawDir" --algorithm histgb --balancing weighted --mode hybrid
# M4s - neural sentence classifier
python -m research.sentence_baseline --raw-dir "$RawDir" --variant D01 --representation neural --balancing weighted
# M4a - neural document classifier
python -m research.document_baseline --raw-dir "$RawDir" --algorithm mlp --balancing weighted --mode document
# M4b - neural hybrid classifier
python -m research.document_baseline --raw-dir "$RawDir" --algorithm mlp --balancing weighted --mode hybrid
```

Pour les expériences sur les phrases, essayez `--variant D01`, `D03a` ou `D03b` et `--balancing natural`, `weighted`, `strict`, `cap2`, `cap4`, `oversample` ou `size_matched`. Certaines combinaisons d'options sont volontairement refusées. Utilisez `--family-weighting` avec TF-IDF et la distribution naturelle, et `--unique-vocabulary` avec TF-IDF et l'oversampling pour reproduire les contrôles correspondants. Les rapports d'origine et les paramètres des runs MLflow indiquent les combinaisons que j'ai réellement utilisées. Ne comparez pas les scores sur les phrases et sur les documents comme s'ils provenaient du même jeu de validation.

## Tester les modèles transformers

### M5a : DistilBERT avec poids figés

Le script nécessite une copie locale de `distilbert/distilbert-base-uncased` dans un dossier nommé d'après la révision exacte du checkpoint (40 caractères). Pour reproduire mes résultats, utilisez la révision d'origine enregistrée dans le run M5a sur MLflow. Le dossier contient les poids safetensors d'origine, les fichiers du tokenizer, la licence et `provenance.json` (champs : `model_id`, `revision`, `checkpoint_type: pretrained_base`, `previous_lingorank_weights: false`, `licence: apache-2.0`). Le script vérifie ces informations et calcule les empreintes des fichiers. Il n'utilise pas et ne télécharge pas mes anciens poids LingoRank.

```powershell
# Set $ModelDir to the authorised pretrained snapshot folder first.
python -m research.transformer_audit --raw-dir "$RawDir" --model-dir "$ModelDir"
python -m research.transformer_baseline --raw-dir "$RawDir" --model-dir "$ModelDir" --variant D01 --balancing natural --device cpu
```

Le script d'audit vérifie les longueurs en tokens. Utilisez `--device cuda` uniquement si un GPU compatible est disponible. Les autres options de nettoyage et d'équilibrage sont accessibles avec `--help`. Ce script entraîne le classifieur par régression logistique, pas le transformer préentraîné.

### M5b : Fine-tuning de DistilBERT

J'ai réalisé ces expériences sur Kaggle. Mon notebook d'origine se trouve maintenant dans [notebooks/M5_distilbert_experiments.ipynb](notebooks/M5_distilbert_experiments.ipynb). Il contient les six expériences M5a avec embeddings figés, les trois expériences de fine-tuning M5b, l'entraînement des modèles de phrases M5c et mon export MLflow.

J'ai gardé la même révision du checkpoint DistilBERT, la seed, les tailles de batch, les paramètres d'entraînement et les règles de validation. J'ai supprimé les cellules temporaires utilisées pour résoudre des problèmes et rendu le chemin d'entrée configurable. Le notebook nécessite un GPU avec CUDA.

#### Préparer les données d'entrée pour Kaggle

Commencez par préparer les fichiers d'origine des phrases de développement pour D01, D03a et D03b. J'ai utilisé le script d'export pour la recherche à distance dans un environnement privé. N'utilisez cette procédure que si vous avez l'autorisation nécessaire pour traiter les datasets sources sur Kaggle. L'option de confirmation ne remplace pas la vérification des conditions d'utilisation des datasets. N'exportez pas le jeu de test réservé.

Exécutez la commande depuis le dossier `experiments`, après avoir suivi les instructions de configuration précédentes :

```powershell
$SentenceExport = Join-Path $env:LINGORANK_RESEARCH_ROOT 'development-sentences'
python -m research.remote.export_development --raw-dir "$RawDir" --output-dir "$SentenceExport" --confirm-private-research
```

Le script d'export nécessite un état Git propre. Utilisez de nouveaux dossiers de sortie pour les deux exports. Ces fichiers contiennent des textes de développement, gardez-les donc en dehors de Git.

Pour M5c, j'ai également besoin des identifiants de familles des documents d'entraînement et de validation. Préparez d'abord les données locales des documents :

```powershell
$Documents = Join-Path $env:LINGORANK_RESEARCH_ROOT 'development-documents'
python -m research.export_documents --raw-dir "$RawDir" --output "$Documents"
```

Je conserve les textes des documents en local. Le notebook n'a besoin que des identifiants des enregistrements et des familles. Le code suivant vérifie que les deux exports utilisent le même split figé et crée `document_families.json` sans inclure le texte des documents.

```powershell
@'
import hashlib
import json
import sys
from pathlib import Path

sentences, documents = map(Path, sys.argv[1:])
sentence_manifest = json.loads((sentences / "manifest.json").read_text(encoding="utf-8"))
document_manifest = json.loads((documents / "document_manifest.json").read_text(encoding="utf-8"))
assert sentence_manifest["test_included"] is False
assert document_manifest["test_included"] is False
assert sentence_manifest["partition_manifest_sha256"] == document_manifest["partition_manifest_sha256"]

families = {}
for name, count in (("train", 471), ("validation", 157)):
    metadata = document_manifest["files"][name]
    payload = (documents / metadata["filename"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    assert len(rows) == count
    families[name] = [
        {"record_id": row["record_id"], "family_id": row["family_id"]}
        for row in rows
    ]
    assert len({row["record_id"] for row in families[name]}) == count

assert not (
    {row["family_id"] for row in families["train"]}
    & {row["family_id"] for row in families["validation"]}
)
(sentences / "document_families.json").write_text(
    json.dumps(families, indent=2), encoding="utf-8"
)
'@ | python - "$SentenceExport" "$Documents"
```

Ajoutez le package de code source de recherche aux données d'entrée privées :

```powershell
New-Item -ItemType Directory -Force "$SentenceExport\\research-code" | Out-Null
Copy-Item -Recurse -Path ".\\research" -Destination "$SentenceExport\\research-code\\research"
```

Le notebook peut aussi utiliser le package `research` depuis un autre dossier monté en définissant `LINGORANK_RESEARCH_SOURCE`. Vérifiez le dossier d'entrée avant de l'envoyer sur Kaggle. Il doit contenir l'export des phrases de développement, les informations sur les familles de documents et le code source de recherche, mais pas les textes des documents, les poids des modèles, les identifiants de connexion ni les données du test réservé. Gardez ces données privées et respectez les conditions de licence des sources.

Ouvrez le notebook sur Kaggle et ajoutez ces données d'entrée. Activez un GPU et l'accès à Internet pour installer les éventuelles bibliothèques manquantes et télécharger la version exacte du checkpoint DistilBERT. Le notebook détecte l'export des phrases grâce à son fichier descriptif ; vous pouvez aussi définir `LINGORANK_KAGGLE_DATA` avec le chemin du dossier d'entrée. Exécutez les sections dans l'ordre, dans une nouvelle session.

Les résultats sont enregistrés localement sur Kaggle, notamment `lingorank-m5a-results.zip`, `lingorank-m5b-results.zip`, `lingorank-m5c-encoders.zip` et `lingorank-mlflow-transfer.zip`. Le notebook n'enregistre pas de modèle dans le registre et n'écrit pas sur le serveur MLflow partagé du groupe.

### M5c : Classifieurs de documents avec transformer

J'ai utilisé des modèles de phrases qui excluent les familles des documents d'entraînement. Le notebook Kaggle entraîne ces modèles si nécessaire ou réutilise le checkpoint M5b correspondant lorsqu'il n'y a pas de chevauchement.

Extrayez `lingorank-m5c-encoders.zip` en dehors du dépôt. Le dossier des encoders doit contenir `sentence_dataset_manifest.json`, `document_families.json`, et les deux dossiers `M5c-D01-natural/` et `M5c-D03a-weighted/`, chacun contenant `sentence_model/` et `sentence_model_report.json`.

Utilisez l'export local des documents préparé plus haut. Définissez `$Encoders` avec le chemin du dossier extrait des encoders :

```powershell
$Output = Join-Path $env:LINGORANK_RESEARCH_ROOT 'm5c-reproduction'
python -m research.transformer_document --documents "$Documents" --encoders "$Encoders" --output "$Output" --device cpu
```

Cette commande entraîne les classifieurs de documents et écrit des rapports de validation locaux. Le code vérifie l'appartenance aux familles et si le réentraînement nécessaire a bien eu lieu. Je n'ai pas ajouté les checkpoints d'origine à Git ; il faut les générer avec le notebook ou les récupérer depuis les artifacts de recherche d'origine, si vous avez l'autorisation d'y accéder.

## M6 : Tester les LLM locaux

Il s'agissait d'une évaluation, pas d'un entraînement. J'ai testé Qwen2.5 1.5B Instruct, SmolLM2 1.7B Instruct et Qwen3 4B Instruct 2507 en utilisant des checkpoints GGUF quantifiés. Le prompt d'origine et le code d'évaluation sont dans `research/llm_evaluator.py`. Le script nécessite un serveur local llama.cpp compatible accessible à l'adresse `http://127.0.0.1:8081`, avec le modèle d'origine et les mêmes paramètres d'exécution. Les fichiers JSON décrivant l'origine du modèle et son environnement d'exécution doivent contenir les identifiants, les révisions, les empreintes et les détails d'exécution d'origine (voir les artifacts MLflow de M6 et le code). Préparez `$Documents` comme indiqué plus haut, puis définissez `$ModelProvenance`, `$RuntimeProvenance` et un nouveau `$Output` en dehors du dossier source :

```powershell
python -m research.llm_evaluator --documents "$Documents" --model-provenance "$ModelProvenance" --runtime-provenance "$RuntimeProvenance" --output "$Output"
```

## Vérifications et limites

Le [package d'entraînement HistGradientBoosting](../cefr_models/histgb/README.fr.md), plus léger, reste la méthode que je recommande pour reproduire le modèle final avec sa calibration. Le code de ce dossier sert à explorer mes expériences précédentes. J'ai conservé le code des modèles et les vérifications du split figé d'origine, et séparé les adresses de suivi MLflow sources et de destination. J'ai vérifié la syntaxe Python, les imports et l'empreinte du catalogue d'origine en préparant ce code pour le groupe. J'ai aussi testé la recherche des runs MLflow importés en utilisant des réponses simulées. Je n'ai pas relancé ces expériences sur le serveur MLflow partagé du groupe ni sur les données d'origine avec ce code. Les résultats exacts peuvent varier si les versions des dépendances ou des checkpoints sont différentes. Le notebook Kaggle est basé sur mon notebook d'origine. Les cellules d'entraînement ont été conservées et la syntaxe Python des cellules de code a été vérifiée. Je ne l'ai pas réexécuté sur GPU depuis son nettoyage. Les données d'origine et les checkpoints générés restent nécessaires pour reproduire les résultats des transformers. Aucun texte brut ni fichier binaire de modèle n'est inclus ici.
