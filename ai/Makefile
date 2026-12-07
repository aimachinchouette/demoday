serve_mlflow:
	docker compose up -d

.PHONY: download_dataset_UniversalCEFR

download_dataset_UniversalCEFR:
	uv run python scripts/download_hf_dataset.py \
		UniversalCEFR/cefr_sp_en \
		--output-dir english_level_classification/data/raw \
		--split train \
		--revision main \
		--force


.PHONY: download_dataset_ReadMe

download_dataset_ReadMe:
	uv run python scripts/download_hf_dataset.py \
		UniversalCEFR/readme_en \
		--output-dir english_level_classification/data/raw \
		--split train \
		--revision main \
		--force

download_dataset_elg_cefr_en:
	uv run python scripts/download_hf_dataset.py \
		UniversalCEFR/elg_cefr_en \
		--output-dir english_level_classification/data/raw \
		--split train \
		--revision main \
		--force


download_dataset_cambridge_exams_en:
	uv run python scripts/download_hf_dataset.py \
		UniversalCEFR/cambridge_exams_en \
		--output-dir english_level_classification/data/raw \
		--split train \
		--revision main \
		--force

download_dataset_icle500_en:
	uv run python scripts/download_hf_dataset.py \
		UniversalCEFR/icle500_en \
		--output-dir english_level_classification/data/raw \
		--split train \
		--revision main \
		--force


COMPOSE = docker compose --env-file .env -f compose.yml

.PHONY: up down logs ps

up:
	$(COMPOSE) up -d

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

ps:
	$(COMPOSE) ps
