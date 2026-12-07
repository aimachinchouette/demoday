from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    db_host: str
    db_name: str
    db_user: str
    db_password: str
    db_port: int

    jwt_secret_key: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7
    predictor_source: str = "mlflow"
    predictor_local_root: str | None = None
    predictor_huggingface_repo: str | None = None
    mlflow_tracking_uri: str = "http://127.0.0.1:5001"
    mlflow_model_uri: str = "models:/english-cefr-classifier@champion"
    mlflow_inference_experiment: str = "english-cefr-inference"
    mlflow_log_inference_metrics: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_url(self) -> URL:
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.db_user,
            password=self.db_password,
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    @property
    def jwt_secret(self) -> str:
        return self.jwt_secret_key

    @property
    def access_token_ttl_min(self) -> int:
        return self.access_token_expire_minutes


@lru_cache
def get_settings() -> Settings:
    return Settings()
