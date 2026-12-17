"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="APP_",
        extra="ignore",
    )

    app_name: str = "Engineering Standards RAG"
    environment: str = "development"
    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/app.db"
    max_upload_bytes: int = Field(
        default=20 * 1024 * 1024,
        gt=0,
    )
    openai_api_key: str | None = None
    metadata_model: str = "gpt-4o-mini"
    rag_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-large"
    chunk_max_chars: int = Field(default=1800, ge=200, le=20000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=2000)
    table_chunk_max_chars: int = Field(
        default=1200,
        ge=200,
        le=20000,
    )
    retrieval_top_k: int = Field(default=10, ge=1, le=100)
    rag_max_standards: int = Field(default=5, ge=1, le=20)
    rag_hits_per_standard: int = Field(default=6, ge=1, le=50)
    rag_max_evidence: int = Field(default=12, ge=1, le=100)
    rag_route_confidence: float = Field(default=0.55, ge=0.0, le=1.0)

    @property
    def documents_dir(self) -> Path:
        """Return the directory containing uploaded source documents."""

        return self.data_dir / "documents"

    @property
    def artifacts_dir(self) -> Path:
        """Return the directory containing generated artifacts."""

        return self.data_dir / "artifacts"

    @property
    def indexes_dir(self) -> Path:
        """Return the directory containing per-standard indexes."""

        return self.data_dir / "indexes"


@lru_cache
def get_settings() -> Settings:
    """Return a cached settings instance."""

    return Settings()
