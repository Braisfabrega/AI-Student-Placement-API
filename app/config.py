"""
Configuration Management (Sessió 4)

Configuració centralitzada amb variables d'entorn i pydantic-settings.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
import logging

PROJECT_ROOT = Path(__file__).parent.parent


class Settings(BaseSettings):
    """Configuració de l'aplicació carregada des de .env."""

    # Model - MUST be set in .env (no hardcoded default)
    MODEL_PATH: str
    METADATA_PATH: str

    # Prediction Logging (JSON Lines file-based)
    PREDICTIONS_LOG_PATH: str = "data/predictions.jsonl"

    # API
    PORT: int = 8000
    HOST: str = "0.0.0.0"

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/api.log"

    # App metadata
    APP_NAME: str = "Student Placement Prediction API"
    APP_VERSION: str = "1.0.0"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }

    def resolve_path(self, path: str) -> Path:
        """Resol un path relatiu al directori arrel del projecte."""
        return PROJECT_ROOT / path


_settings = None


def get_settings() -> Settings:
    """Get settings singleton (enables test overrides)."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def setup_logging(log_file: str = None):
    """Configura el logging bàsic."""
    log_level = logging.INFO
    handlers = [logging.StreamHandler()]

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


# Module-level instance per imports fàcils: from app.config import settings
settings = get_settings()
