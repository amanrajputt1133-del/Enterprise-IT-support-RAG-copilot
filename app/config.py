"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


ProviderType = Literal["mock", "openai", "gemini", "ollama"]


class Settings(BaseSettings):
    """Central settings for LLM providers, ChromaDB, chunking, and LangGraph routing."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Enterprise IT Support RAG Copilot"
    app_version: str = "0.1.0"

    # Provider settings
    llm_provider: ProviderType = "mock"
    embedding_provider: ProviderType = "mock"

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Gemini
    google_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    gemini_embedding_model: str = "models/text-embedding-004"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_embedding_model: str = "nomic-embed-text"

    # Storage paths
    chroma_persist_dir: str = "./storage/chroma_db"
    chroma_collection_name: str = "it_support_kb"
    escalation_db_path: str = "./storage/escalations.db"
    knowledge_base_dir: str = "./data/knowledge_base"
    auto_ingest_on_startup: bool = True

    # Chunking, hybrid retrieval, and escalation parameters
    chunk_size: int = 750
    chunk_overlap: int = 120
    retrieval_top_k: int = 4
    hybrid_search_enabled: bool = True
    min_relevance_score: float = 0.28
    max_failed_attempts_before_escalation: int = 2

    # Optional enterprise admin API key (empty = disabled for local dev)
    admin_api_key: str = ""

    def ensure_storage_dirs(self) -> None:
        """Create required local storage directories if they do not exist."""
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.escalation_db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.knowledge_base_dir).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.ensure_storage_dirs()
    return settings
