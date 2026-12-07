# Lingorank
Lingorank est support d'apprentissage d'anglais utilisant des flux RSS et des modèles IA.

Lingorank répond à une problématique: une grande partie des ressources informationnelles (surtout informatique) est publiée en anglais, mais la langue reste un frein pour beaucoup de Français.

Lingorank est un agrégateur de flux RSS qui classifie les contenus en fonction du niveau d'anglais, basé sur la classification CEFR et offre entre autre à l'utilisateur la possibilité :
- de filtrer ses contenus en fonction du niveau d'anglais
- de transformer un texte anglais dans un niveau adapté.

On utlise 2 modèles IA:
- CEFR_classifier entrainé pour classifier les items RSS
- CEFR_transformer pour transformer les items dans un niveau CEFR donné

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
  - adapte la complexité linguistique d'un artcile à la demande

La backend utilise:
- python / fastapi pour l'api
- Un base de données postgres pour l'enregistrement des flux avec leur catégorisation CEFR
- un worker pour récupérer les items des flux RSS
- un worker de classification
- un worker de transformation

### architecture globale
![backend_architecture](./docs/diagrams/backend-architecture.png)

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

#### Worker classification CEFR
Il prend en entrée un texte, et un niveau CEFR cible.
Il sollicite le modèle transformerCEFR pour transformer le texte dans le niveau cible.


## Frontend RSS
Interface web qui permet à un utilisateur de :
  - s'abonner à des flux RSS (et se déabonner)
  - de consulter et filter ses contenus RSS
  - de transformer la complexité d'un texte
Le front est développé en React, pour faciliter éventuellement un développement mobile.

## Entrainement des modèles
On usilise mlflow pour tracer les entrainement.

### Modèle classification niveau anglais
(à compléter)
- choix des dataset
- analyse des datas
- processing datas
- choix modeles / retenu
- entrainement
- évaluation
- benchmark
- déploiement
- interface modèle (IN et OUT du modèle)

choix modele de base : DistilBERT
classifier : HistGradientBoosting

approche de classification:
- on associe plusieurs notes à un texte. une pour complexité orthographique, conjugaison ...
- on combine les notes précédentes pour générer note globale

Le modèle doit prendre entrée un texte et nous ressortir pour chaque sous catégories les proba de classification A1: 5%, A2: 10%, ...
Idéalement notre modèle serait constituer d'un modele avec autant de head de classification que de sous catégories - afin de limiter le nombre de modèles et mutualiser "la compréhension du langage"

Un article est découpé en phrases et chaque phrase est notéee. On pondère ensuite ces notes pour la notes globale d'un article.



problématiques:
- dataset avec texte court



### Modèle transformer
