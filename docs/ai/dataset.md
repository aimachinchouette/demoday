# Dataset

Stratégie:
- identifier datasets potentiels
- sélectionner les plus adapatés
- analyser chaque datasets
- préprocesser les datasets (clean, duplication)
- Création de dataset unique en concaténant tous les datasets (avec shuffle pour alterner phrases simple et documents)
- préprocessing datasest unifié
- Création de jeu de test / train / val


## Comparatif des datasets CEFR
Nous avons identifié un certains nombre de dataset.

| Dataset | Volume | Type de contenu | Granularité | Labels / niveaux | Méthode d'annotation | Accès / Licence | Intérêt pour le projet | Où trouver le dataset |
|---|---:|---|---|---|---|---|---|---|
| UniversalCEFR | ~14 663 | Corpus multi-sources : textes de référence et productions d'apprenants | Phrases et documents | A1 à C2, avec variantes (+) | Labels harmonisés à partir des corpus sources | Public, licences mixtes | Base de départ harmonisée, multi-sources, avec métadonnées CEFR normalisées | [Hugging Face – UniversalCEFR](https://huggingface.co/UniversalCEFR/datasets) · [GitHub – Data Directory](https://github.com/UniversalCEFR/universalcefr-data-directory) |
| ELG-CEFR-EN | ~712 | Textes anglais de référence, pédagogiques | Document complet | A1 à C2, avec niveaux intermédiaires | Annotation manuelle par 3 annotateurs | Public, licence à vérifier | Documents complets avec annotations humaines, très pertinent pour la classification documentaire | [Hugging Face – ELG-CEFR-EN](https://huggingface.co/datasets/UniversalCEFR/elg_cefr_en) · [EDIA – Téléchargement / demande d'accès](https://www.edia.nl/resources/elg/downloads) |
| CEFR-SP | 17 676 (original) / 10 004 (UniversalCEFR) | Phrases anglaises de référence | Phrase | A1 à C2 | Annotation manuelle par 2 professionnels de l'enseignement | Public, CC BY-NC-SA 4.0 | Volume important pour apprendre les caractéristiques lexicales, grammaticales et syntaxiques des niveaux CEFR | [GitHub – CEFR-SP original](https://github.com/yukiar/CEFR-SP) · [Hugging Face – version UniversalCEFR](https://huggingface.co/datasets/UniversalCEFR/cefr_sp_en) |
| OneStopEnglish | 567 (189 articles × 3 versions) | Articles réécrits à différents niveaux | Document complet | Elementary / Intermediate / Advanced | Trois versions de difficulté du même article | Public, CC BY-SA 4.0 | Très intéressant pour apprendre la difficulté relative à contenu éditorial constant | [GitHub – OneStopEnglishCorpus](https://github.com/nishkalavallabhi/OneStopEnglishCorpus) · [Publication ACL](https://aclanthology.org/W18-0535/) |
| Cambridge Exams – Xia et al. (2016) | ~331 | Textes de lecture destinés aux apprenants d'anglais | Document complet | A1 à C2 | Textes associés à des niveaux CEFR | Public, CC BY-NC-SA 4.0 selon le répertoire | Renforcement de la classification documentaire avec des textes de lecture complets | [Hugging Face – Cambridge Exams](https://huggingface.co/datasets/UniversalCEFR/cambridge_exams_en) · [ILEX – Ressources originales](https://ilexir.co.uk/datasets/index.html) |
| ICLE500 | 500 (495 dans UniversalCEFR) | Essais argumentatifs d'apprenants | Document complet | A1 à C2, avec variantes | Évaluation selon une grille CEFR Written Assessment | Public, licence à clarifier | Complément pour les textes longs et l'analyse de productions écrites | [UCLouvain – Dataverse / téléchargement](https://doi.org/10.14428/DVN/RIOSSC) · [Hugging Face – ICLE500](https://huggingface.co/datasets/UniversalCEFR/icle500_en) |
| EFCAMDAT | ~1 180 310 | Productions écrites d'apprenants | Essais / textes | 16 niveaux internes alignés sur le CEFR | Niveau de l'apprenant issu de son parcours ou test | Accès sur demande académique | Recherche complémentaire sur les caractéristiques linguistiques des apprenants, très gros volume | [University of Cambridge – EFCAMDAT](https://ef-lab.mmll.cam.ac.uk/EFCAMDAT.html) |
| Write & Improve 2024 | ~23 000 | Productions écrites d'apprenants | Essai complet | Labels CEFR indicatifs | Évaluation par examinateurs certifiés, annotations grammaticales | Licence restrictive, usage non commercial | Intéressant pour étudier les erreurs et la maîtrise linguistique, mais contraintes juridiques importantes | [Cambridge – Write & Improve Corpus 2024](https://researchdatasets.cambridge.org/datasets/write-and-improve-corpus-2024) |


> **_NOTE:_** Nous avons en plus, un dataset maison constitué et évalué par Daniel (expert anglais / prof)

## Datasets retenus

| Sélection | Dataset | Justification | Raison d'exclusion |
|:---:|---|---|---|
| [x] | UniversalCEFR | Base de départ harmonisée | — |
| [x] | ELG-CEFR-EN | Documents complets avec annotations humaines | — |
| [x] | CEFR-SP | Volume important pour apprendre les caractéristiques linguistiques | — |
| [ ] | OneStopEnglish | Très intéressant pour la difficulté relative | Classification sur 3 niveaux uniquement |
| [x] | Cambridge Exams | Renforcement de la classification documentaire | — |
| [x] | ICLE500 | Complément pour les textes longs | — |
| [ ] | EFCAMDAT | Recherche complémentaire sur le langage des apprenants | Nécessite une demande d'accès explicite |
| [ ] | Write & Improve | Intéressant pour les erreurs et la maîtrise linguistique | Contraintes juridiques importantes |
| [x] | Dataset Daniel | Dataset constitué par un expert | — |

### Données utilisées pour le modèle retenu
Le modèle retenu (HistGradientBoosting) a été préparé à partir de quatre datasets disponibles via UniversalCEFR :

| Dataset | Type de texte | Enregistrements |
|---|---|---:|
| CEFR-SP | Phrases | 10 004 |
| ReadMe++ | Phrases | 2 822 |
| ELG-CEFR-EN | Documents | 712 |
| Cambridge Exams | Documents | 331 |
| **Total** | | **13 869** |

Après nettoyage et regroupement des textes similaires en familles, il reste 13 608 textes : 12 821 phrases et 787 documents.
Chaque famille est affectée à un seul jeu, pour limiter les fuites de données :

| Jeu | Phrases | Documents |
|---|---:|---:|
| Train | 7 694 | 471 |
| Validation | 2 563 | 157 |
| Test | 2 564 | 159 |

Le modèle retenu est entraîné sur les 471 documents du jeu Train.
Le détail est dans [la doc du modèle](../../ai/CEFR_classification/cefr_models/histgb/README.fr.md).

### Points de vigilance
- certaines données sont potentiellement dupliquées entre les datasets
- format des text. mix entre phrases simples et articles

## Analyse des datasets

### Points de vigilance
- certaines données ne paraissent pas dupliquées mais diffèrent d'une lettre -> analyse fuzz
- La répartirion des classes n'est pas uniforme -> voir train_test_split avec stratify et SMOTE
- on devra faire des entrainement/evaluation sur plusieurs type de datasets -> @todo mettre en place mecanique pour industrialiser les tests

### Processing datasets
- suppression des doublons
- suppression des datas "proches" ? estimer la volumétrie et estimer impact
...
