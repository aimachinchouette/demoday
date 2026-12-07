include .env
IMAGE_API = testouille_api

serve_db_api:
	docker compose up api-db -d
	docker compose up adminer -d

serve_api_dev:
	uv run --env-file .env uvicorn main:app --host 127.0.0.1 --port ${API_PORT} --reload

build_docker_api:
	docker build -t ${IMAGE_API} ./

run_docker_api:
	docker run --rm -p 127.0.0.1:6002:8000 ${IMAGE_API}

run_docker_api_dev:
	docker run --rm \
		-p 127.0.0.1:6002:8000 \
		-v "$PWD/api:/app/api" \
		"${IMAGE_API}" \
		uv run --no-sync uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

push_docker_api:
	docker tag ${IMAGE_API} xavierguyard/${IMAGE_API}
	docker push xavierguyard/${IMAGE_API}

db_recreate_full_dev:
	uv run python -m scripts.reset_database
	uv run python -m scripts.create_tables
	uv run python -m scripts.seed_test_data


db_create_tables:
	uv run python -m scripts.create_tables

db_seed_test_datas:
	uv run python -m scripts.seed_test_data

db_reset_database:
	uv run python -m scripts.reset_database

create_user:
	uv run python -m scripts.create_user

fetch_rss:
	uv run python -m workers.fetch_rss

evaluate_missing_cefr:
	uv run python -m workers.evaluate_missing_cefr

predict_text:
	uv run python -m workers.predict_text --text "$(text)"

list_mlflow_models:
	uv run --env-file .env python -m scripts.list_mlflow_models
