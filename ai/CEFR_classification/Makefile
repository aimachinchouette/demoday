preprocess_basic:
	uv run python datasets/preprocessing_basic.py

preprocess_near_duplicate_filtered:
	uv run python datasets/preprocessing_near_duplicate_filtered.py

preprocess_near_duplicate_filtered_balanced:
	uv run python datasets/preprocessing_near_duplicate_filtered_balanced.py

train1:
	uv run python train.py training_configurations/tfidf_baseline.yaml
train2:
	uv run python train.py training_configurations/tfidf_near_duplicate_filtered.yaml

train3:
	uv run python train.py training_configurations/tfidf_near_duplicate_filtered_balanced.yaml

train4:
	uv run python train.py training_configurations/minilm_torch_near_duplicate_filtered.yaml

evaluate1:
	uv run python evaluate.py ./evaluation_configurations/tfidf_baseline.yaml

evaluate2:
	uv run python evaluate.py ./evaluation_configurations/minilm_torch_near_duplicate_filtered.yaml

evaluate3:
	uv run python evaluate.py ./evaluation_configurations/openai_prompt_near_duplicate_filtered.yaml

grid_search1:
	uv run python grid_search.py ./cefr_models/tfidf_logistic_regression/grid_search.yaml

grid_search2:
	uv run python grid_search.py ./cefr_models/minilm_torch/grid_search.yaml

model_c_assets_download:
	uv run python hf_model_assets.py download

model_c_assets_audit:
	uv run python hf_model_assets.py audit
