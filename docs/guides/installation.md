# Guide installation

```bash
git clone git@github.com:aimachinchouette/demoday.git
cd demoday
```

Le code est divisé en 3 blocs indépendants:
- ai
- backend
- frontend

## AI
```bash
cd ai
uv sync
cp .env.example .env
```

### Configuration .env
Ajuster dans le .env le port d'écoute local de mlflow MLFLOW_PORT
La configuration par défaut utilise une base postgres local et un stockage des artefacts dans un volume docker local.
Il est  possible de configurer :
- une base de données Neon ou Supabase
- un stockage S3 pour les artefacts

#### stockage artefacts mlflow
Avec S3
```
MLFLOW_ARTIFACTS_DESTINATION=s3://jedha-lingorank-205080701346-eu-west-3-an/mlflow
AWS_DEFAULT_REGION=eu-west-3
AWS_ACCESS_KEY_ID=xxxxxx
AWS_SECRET_ACCESS_KEY=xxxxxx
```

Stockage local
```
MLFLOW_ARTIFACTS_DESTINATION=/mlflow/artifacts
```
Il faut monter un volume docker pour la persistence

#### stockages métriques mlflow

avec base de données postgres (local, docker, ...)
```
MLFLOW_DB_NAME=mlflow
MLFLOW_DB_USER=mlflow
MLFLOW_DB_PASSWORD=mlflow_db_password
MLFLOW_BACKEND_STORE_URI=postgresql://${MLFLOW_DB_USER}:${MLFLOW_DB_PASSWORD}@mlflow-db:5432/${MLFLOW_DB_NAME}
MLFLOW_DB_PORT=5002
```

Avec Neon
```
MLFLOW_BACKEND_STORE_URI=postgresql://neondb_owner:XXXXXXXXX@ep-royal-surf-bj040ipx-pooler.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require
```

Avec Supabase
```
MLFLOW_BACKEND_STORE_URI=postgresql://postgres:password@db.xxxx.supabase.co:5432/postgres?sslmode=require
```

### MlFlow
Lancer le serveur mlflow
```bash
make serve_mlflow
```
Le serveur mlflow devrait être accessible à cette adresse:
[http://127.0.0.1:5001/](http://127.0.0.1:5001/)
Adapter le port en fonction de la variable d'environnement MLFLOW_PORT

### Test entrainement
> [!NOTE]
> Toute la partie ai/ est à reprendre complétement, elle est là dans un premier pour tester.



```bash
make download_dataset_UniversalCEFR
make download_dataset_ReadMe
cd CEFR_classification
make preprocess_basic
make train1        # baseline TF-IDF
```
L'entrainement doit être visible dans mlflow

```bash
make evaluate1
```
L'évaluation doit aussi être visible dans mlflow


Pour entrainer le 2ème modèle
```bash
make train4        # MiniLM
make evaluate2
```



## Backend
```bash
cd backend
uv sync
cp .env.example .env
```

Adapter le .env si besoin:
- setter JWT_SECRET_KEY
- les ports d'écoute

### DB
la stack docker compose comporte aussi adminer pour faciliter l'exploration de la db en dev (pgadmin est présent mais commenté dans `compose.yml`).
Par défaut:
- adminer - [http://127.0.0.1:5006/](http://127.0.0.1:5006/)

Pour configurer la connexion, il faut reprendre les paramètres de connexion du .env en faisant attention au dbhost qui doit correspondre à l'host db docker: api-db

Lancer la DB rss (+ adminer);
```bash
make serve_db_api
```

Init DB
```bash
make db_create_tables
```

Enregistrement datas de test
```bash
make db_seed_test_datas
```
Il y a 2 users prédéfini avec quelques flux rss
test@example.com / TestPassword123!
reader@example.com / ReaderPassword123!

Pour un reset complet de la db de dev:
```bash
make db_recreate_full_dev
```


### Workers
Pour mettre à jour les flux rss:
```bash
make fetch_rss
```
Pour évaluer les items qui n'ont pas d'évaluation cefr
```bash
make evaluate_missing_cefr
```


### server api
Lancer le service API 
```bash
make serve_api_dev
```
Le health check (test aussi connexion db) devrait passer. Par défaut:
[http://127.0.0.1:5003/health](http://127.0.0.1:5003/health)

La doc swagger:
[http://127.0.0.1:5003/docs](http://127.0.0.1:5003/docs)

## Frontend
```bash
cd frontend
cp .env.example .env
npm install
```

adapter les variable:
VITE_API_URL url -> backend
VITE_PORT -> port d'ecoute front

lancer le serveur:
```bash
npm run dev
```
Par défaut le front est accessible
[http://127.0.0.1:5007](http://127.0.0.1:5007)
