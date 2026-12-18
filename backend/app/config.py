"""Application configuration loaded from environment variables and `.env`."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root: histopathology-ai/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Multimodal Histopathology AI API"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = True

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'histopathology.db').as_posix()}"
    data_dir: str = str(PROJECT_ROOT / "data")
    models_dir: str = str(PROJECT_ROOT / "models")
    reports_dir: str = str(PROJECT_ROOT / "reports")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def resolved_database_url(self) -> str:
        if self.database_url.startswith("sqlite:///./"):
            rel = self.database_url.replace("sqlite:///./", "", 1)
            return f"sqlite:///{(PROJECT_ROOT / rel).resolve().as_posix()}"
        return self.database_url

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def models_path(self) -> Path:
        path = Path(self.models_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def reports_path(self) -> Path:
        path = Path(self.reports_dir)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


settings = Settings()
