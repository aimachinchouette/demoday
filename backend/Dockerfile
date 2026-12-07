FROM python:3.12-slim

# Installer uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Installer les dépendances à partir du lockfile
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# Copier le code de l’API
COPY api/ ./api/

EXPOSE 8000

CMD ["uv", "run", "--no-sync", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
