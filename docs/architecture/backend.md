# backend

## stack technique (à revoir)
| Technologie | Motivation | Usage dans le projet |
|---|---|---|
| Python 3.12 | Écosystème mature pour le web et le parsing de flux | Langage du backend |
| uv | Installation rapide, lockfile reproductible | Gestion des dépendances et de l'environnement, build Docker |
| FastAPI | Async natif, validation Pydantic, OpenAPI généré | API REST `/api/v1` |
| Uvicorn | Serveur ASGI de référence pour FastAPI | Exécution de l'API |
| Pydantic / pydantic-settings | Validation stricte et config typée | Schémas d'entrée/sortie, lecture des variables d'env |
| SQLAlchemy 2 (async) + asyncpg | ORM moderne, driver Postgres async performant | Accès à la base, requêtes, `INSERT ... ON CONFLICT` |
| PostgreSQL | Déjà en place, recherche plein texte intégrée | Stockage, déduplication des articles, recherche (`tsvector`) |
| PyJWT | Bibliothèque JWT simple et courante | Access tokens utilisateur et admin (secrets et audiences distincts) |

