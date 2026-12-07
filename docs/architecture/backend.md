# backend

## stack technique
| Technologie | Motivation | Usage dans le projet |
|---|---|---|
| Python 3.11 | Écosystème mature pour le web et le parsing de flux | Langage du backend |
| uv | Installation rapide, lockfile reproductible | Gestion des dépendances et de l'environnement, build Docker |
| FastAPI | Async natif, validation Pydantic, OpenAPI généré | API REST `/api/v1` |
| Uvicorn | Serveur ASGI de référence pour FastAPI | Exécution de l'API |
| Pydantic / pydantic-settings | Validation stricte et config typée | Schémas d'entrée/sortie, lecture des variables d'env |
| SQLAlchemy 2 + psycopg 3 | ORM moderne, driver Postgres courant | Accès à la base (sessions synchrones), requêtes |
| PostgreSQL | Déjà en place, robuste | Stockage des utilisateurs, flux, articles et niveaux CEFR ; recherche par `ILIKE` sur le titre et le contenu |
| PyJWT | Bibliothèque JWT simple et courante | Access tokens utilisateur et admin (secrets et audiences distincts) |
| argon2-cffi | Hachage de mots de passe recommandé | Stockage des mots de passe utilisateur |
| MLflow | Un seul service pour suivre et distribuer les modèles | Chargement du modèle de classification (source par défaut, `PREDICTOR_SOURCE=mlflow`) |
| scikit-learn | Bibliothèque du modèle retenu | Exécution du classifieur HistGradientBoosting |
| CodeCarbon | Estimer l'énergie consommée | Mesure pendant l'inférence, envoyée à MLflow quand `MLFLOW_LOG_INFERENCE_METRICS=true` |

## workers
| Worker | Commande | Rôle |
|---|---|---|
| Worker RSS | `make fetch_rss` | Parcourt les flux enregistrés et enregistre les nouveaux articles |
| Worker CEFR | `make evaluate_missing_cefr` | Classe les articles sans niveau avec le modèle et enregistre le niveau en base |

Le worker CEFR a besoin d'un serveur MLflow joignable quand `PREDICTOR_SOURCE=mlflow`.
