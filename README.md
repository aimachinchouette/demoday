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


### architecture globale
![architecture](./docs/demoday_presentation/architecture-overview_fond_transparent.drawio.png)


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


### api

Les ressources RSS cont personnelles.
Les routes sur les ressources personnelles sont protégées et demande une authentification préalable.
Nous utilisons un système de jeton JWT.
On récupère un jeton sur /auth/login en fournissant login/password.
Toutes les routes ci-dessous sont préfixées par `/api/v1`. Le contrôle de santé est sur `/health`.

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
| GET | `/items` | Liste paginée par curseur. Filtres : `filter` (all/unread/starred), `feed_id`, `folder`, `since`, `q` (recherche dans le titre et le contenu), `limit` (20 par défaut, 100 au maximum), `cursor`. |
| GET | `/items/{id}` | Contenu complet d'un article. |
| PATCH | `/items/{id}/state` | Marque lu/non lu ou favori. |

### db
![db-schema](./docs/diagrams/db-schema.png)

### workers
Les workers sont des commandes lancées à la demande depuis `backend/` (`make fetch_rss`, `make evaluate_missing_cefr`). Il n'y a pas de file d'attente ni de planification dans le code.


#### Worker fetchRss
Il parcourt tous les flux enregsitrés.
Pour chaque flux il récupère les items et enregistré dans notre base de données nouveaux items

#### Worker classification CEFR
Il sélectionne les articles qui n'ont pas encore de niveau CEFR.
Pour chaque article, il soumet le titre et le contenu au modèle de classification et enregistre le niveau prédit dans la BDD.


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

fonctionnement du modèle retenu :
- le texte entier (titre et contenu de l'article) est transformé en 32 features numériques (vocabulaire, structure des phrases, lisibilité)
- un classifieur HistGradientBoosting prédit un niveau parmi A1, A2, B1, B2, C1, C2
- les probabilités sont calibrées ; le niveau prédit est enregistré avec l'article
