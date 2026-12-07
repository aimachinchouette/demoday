# Models training

## stack technique
| Tool | Usage | Motivation |
|---|---|---|
|github|paratage code|la référence|
|Docker hub|publication image docker|la référence|
|mlflow|Tracer entrainement + metriques de suivis|la référence - un unique service pour centraliser les traitements des modeles|
|S3|stockage artefacts/model de dev via mlflow|pas cher, facile a maintenir, haute dispo, connexion aisée avec mlflow|
|Neon|stockage infos training/inferences via mlflow|gratuit, dispo h24, suffisant pour metadatas, connexion aisée avec mlflow|
|Huggingface|déploiment modèles de prod|la référence|
|scikit-learn|entrainement des modèles|la référence|

## Workflow training

0. load dataset
1. analyse dataset
2. process dataset
   - clean
   - merge
   - split
3. train model
4. evaluate model


