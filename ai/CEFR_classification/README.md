# CEFR classification: Model C

> Le modèle retenu pour LingoRank (HistGradientBoosting sur 32 features de documents) est documenté dans
> [cefr_models/histgb/README.fr.md](./cefr_models/histgb/README.fr.md) ([English](./cefr_models/histgb/README.md)).

Model C is integrated as `model_c_histgb` and implements the existing `BaseModel`
contract. The four YAMLs in `training_configurations/` select the document-only,
sentence-only, combined-minimal and combined-full feature sets. Each points to the
current `text` / `cefr_level` CSVs and disables automatic MLflow Registry
registration.

The sentence-based variants require the frozen DistilBERT checkpoint. From this
directory, run `uv run --project .. python hf_model_assets.py download` in an
environment authenticated for the private Hugging Face repository. The script
downloads only the six pinned checkpoint files into `model_assets/distilbert/`
and verifies their SHA-256 hashes. Use `uv run --project .. python
hf_model_assets.py audit` to verify them offline. Alternatively, place the six
files there manually. Set `MODEL_C_CHECKPOINT` to that directory (or set
`model.config.checkpoint_path` in a YAML). The document-only variant does not
require this checkpoint. The checkpoint is copied into the model artifacts when
saving a sentence-based model, so the PyFunc model can be loaded independently
afterward.

The original Model C manifest selected `combined_minimal_histgb` using its
training-only stratified group CV. These CSVs do not retain `document_family_id`;
training here therefore does **not** reproduce that grouped CV or the original
leakage audit. The original selection is not a claim about results on these CSVs.
No training or Registry version creation is performed as part of this integration.
