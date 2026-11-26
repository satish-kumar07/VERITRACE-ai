"""Application configuration loaded from environment variables."""
import os
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.path.join(Path(__file__).resolve().parent.parent.parent, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    APP_NAME: str = "VERITRACE AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "qwen3:8b"
    OLLAMA_TIMEOUT: int = 120

    # Search
    SEARCH_PROVIDER: str = "duckduckgo"
    SEARCH_MAX_RESULTS: int = 10
    SERPAPI_KEY: str = ""

    # Pipeline limits
    MAX_CLAIMS_PER_ARTICLE: int = 20
    MAX_SEARCH_QUERIES_PER_CLAIM: int = 5
    MAX_EVIDENCE_PER_CLAIM: int = 20
    MAX_RESEARCH_LOOPS: int = 3
    REQUEST_TIMEOUT: int = 30

    # ML Models
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    NLI_MODEL: str = "cross-encoder/nli-deberta-v3-base"

    # Database
    DATABASE_PATH: str = "veritrace.db"

    # CORS
    CORS_ORIGINS: List[str] = ["*"]

    # Backend
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = 8000


settings = Settings()
