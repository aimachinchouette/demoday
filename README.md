# Lingorank
Lingorank est support d'apprentissage d'anglais utilisant des flux RSS et des modèles IA.

Lingorank répond à une problématique: une grande partie des ressources informationnelles (surtout informatique) est publiée en anglais, mais la langue reste un frein pour beaucoup de Français.

Lingorank est un agrégateur de flux RSS qui classifie les contenus en fonction du niveau d'anglais, basé sur la classification CEFR et offre entre autre à l'utilisateur la possibilité :
- de filtrer ses contenus en fonction du niveau d'anglais
- de mettre des articles en favoris et de suivre les articles lus
- d'écouter un article (lecture audio)

On utilise un modèle IA :
- CEFR_classifier, entrainé pour classifier les items RSS (HistGradientBoosting sur 32 features linguistiques)

Évolution envisagée : un modèle CEFR_transformer pour réécrire un texte dans un niveau CEFR donné (simplification des articles). Il n'est pas encore développé.

## Présentation Demo Day
Les supports de la présentation sont dans [docs/demoday_presentation](./docs/demoday_presentation) :

| Fichier | Contenu |
|---|---|
| [Presentation-LingoRank.pptx](./docs/demoday_presentation/Presentation-LingoRank.pptx) | Le deck : 8 slides de présentation, la vidéo de démo intégrée et une annexe « glossaire et calibration » (11 slides dans le fichier, dont 2 masquées pour les vitesses de la vidéo) |
| [Demo-LingoRank.mp4](./docs/demoday_presentation/Demo-LingoRank.mp4) | La vidéo de démo seule (1 min 07) |
| [architecture-overview_fond_transparent.drawio.png](./docs/demoday_presentation/architecture-overview_fond_transparent.drawio.png) | Le diagramme d'architecture |

Déroulé du deck :

| Partie | Slides | Intervenant |
|---|---|---|
| Introduction | 1-2 | Georgi |
| Démo (parcours et vidéo) | 3-4 | Nicolas |
| Architecture | 5 | Xavier |
| Modèle (données, comparaison, modèle retenu) | 6-7 | Daniel |
| Conclusion et prochaines étapes | 8 | Daniel |
| Annexe : glossaire et effet de la calibration | 9 | si besoin |

La vidéo montre le parcours utilisateur : connexion, ajout d'un flux RSS, filtre par niveau CEFR, lecture et écoute d'un article, favoris, articles lus, thèmes d'affichage.
Dans le deck, des boutons 1×, 1,25× et 1,5× sous la vidéo permettent de choisir sa vitesse (deux slides masquées portent les versions accélérées).

À noter : dans la vidéo, les niveaux CEFR affichés sont des valeurs d'exemple fixées en base pour la démo, pas des prédictions du modèle.

## Présentation
Inforank est constituté de 3 blocs:
- l'entrainement des modèles
- le backend RSS
- le frontend RSS

## Backend RSS
Le backend:
  - fournit une API pour administrer les flux et l'authentidfication
  - gère le process de récupération des flux
  - opère la classification des éléments récupérés automatiqument

La backend utilise:
- python / fastapi pour l'api
- Un base de données postgres pour l'enregistrement des flux avec leur catégorisation CEFR
- un worker pour récupérer les items des flux RSS
- un worker de classification

### architecture globale
![architecture](./docs/demoday_presentation/architecture-overview_fond_transparent.drawio.png)

### api

Les ressources RSS cont personnelles.
Les routes sur les ressources personnelles sont protégées et demande une authentification préalable.
Nous utilisons un système de jeton JWT.
On récupère un jeton sur /auth/login en fournissant login/password

Authentification (publique)
| Méthode | Route | Rôle |
|---|---|---|
| POST | `/auth/login` | Connexion e-mail + mot de passe. Web : refresh token en cookie HttpOnly. Mobile : refresh token dans le JSON. En-tête `X-Client` obligatoire. |
| POST | `/auth/refresh` | Nouvel access token (rotation du refresh token). |
| POST | `/auth/logout` | Révoque le refresh token et efface le cookie. |

Flux (nécessite token utilisateur)
| Méthode | Route | Rôle |
|---|---|---|
| GET | `/feeds` | Liste les abonnements, avec le nombre d’articles non lus. |
| GET | `/feeds/{id}` | Récupère les détails d’un abonnement, avec le nombre d’articles non lus. |
| POST | `/feeds` | S’abonne à un flux et lance une première synchronisation. |
| PATCH | `/feeds/{id}` | Modifie le titre personnalisé ou le dossier. |
| DELETE | `/feeds/{id}` | Se désabonne du flux. |

Articles (nécessite token utilisateur)
| Méthode | Route | Rôle |
|---|---|---|
| GET | `/items` | Liste paginée par curseur. Filtres : `filter` (all/unread/starred), `feed_id`, `folder`, `since`, `q` (recherche plein texte), `limit`. |
| GET | `/items/{id}` | Contenu complet d'un article. |
| PATCH | `/items/{id}/state` | Marque lu/non lu ou favori. |

### db
![db-schema](./docs/diagrams/db-schema.png)

### workers
Les workers fonctionnent de manière asynchrone car les traitements sont potentiellement long.
On amorce les traitements en publiant en publiant dans une queue (à définir)


#### Worker fetchRss
Il parcourt tous les flux enregsitrés.
Pour chaque flux il récupère les items et enregistré dans notre base de données nouveaux items

#### Worker classification CEFR
Il prend entrée une liste d'item rss.
Pour chaque item, il sollicite le modèle de classification pour évaluer la complexité linguistique et enregistre le résultats dans la BDD.

## Frontend RSS
Interface web qui permet à un utilisateur de :
  - s'abonner à des flux RSS (et se déabonner)
  - de consulter et filter ses contenus RSS par niveau CEFR
  - de mettre des articles en favoris et de retrouver les articles à lire
  - d'écouter un article (voix américaine ou britannique, trois vitesses)
  - de choisir un thème d'affichage (clair, sombre, contraste élevé)
Le front est développé en React, pour faciliter éventuellement un développement mobile.

## Entrainement des modèles
On usilise mlflow pour tracer les entrainement.

### Modèle classification niveau anglais
- choix des dataset
- analyse des datas
- processing datas
- choix modeles / retenu
- entrainement
- évaluation
- benchmark
- déploiement
- interface modèle (IN et OUT du modèle)

modèle retenu : HistGradientBoosting sur 32 features linguistiques, avec calibration des probabilités.
DistilBERT, un MLP, TF-IDF et un LLM en zero-shot ont été testés et comparés, mais pas retenus.

Résultats du modèle retenu sur le test final (159 documents réservés) : accuracy 76,7 %, macro F1 76,5 %, 97,5 % à un niveau CEFR près, 7,86 ms par document sur CPU.
Le détail est dans [ai/CEFR_classification/cefr_models/histgb/README.fr.md](./ai/CEFR_classification/cefr_models/histgb/README.fr.md).

approche de classification:
- on associe plusieurs notes à un texte. une pour complexité orthographique, conjugaison ...
- on combine les notes précédentes pour générer note globale

Le modèle doit prendre entrée un texte et nous ressortir pour chaque sous catégories les proba de classification A1: 5%, A2: 10%, ...
Idéalement notre modèle serait constituer d'un modele avec autant de head de classification que de sous catégories - afin de limiter le nombre de modèles et mutualiser "la compréhension du langage"

Un article est découpé en phrases et chaque phrase est notéee. On pondère ensuite ces notes pour la notes globale d'un article.

