"""Application configuration loaded from environment variables / .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized runtime configuration.

    All values can be overridden via environment variables or a `.env` file
    in the project root. See `.env.example` for the full reference.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM (vllm-metal OpenAI-compatible server)
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_model: str = "mlx-community/Qwen2.5-7B-Instruct-4bit"
    vllm_api_key: str = "not-needed"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Web search
    searxng_url: str = "http://127.0.0.1:8888"

    # Local vector store
    chroma_persist_dir: str = "./data/chroma"

    # Research agent behaviour
    max_research_iterations: int = 3
    max_search_results: int = 5
    max_subquestions: int = 5

    # API server
    api_host: str = "127.0.0.1"
    api_port: int = 8001
    cors_origins: list[str] = ["http://localhost:3000"]

    # Logging
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
