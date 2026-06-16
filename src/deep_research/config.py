"""Application configuration loaded from environment variables / .env file."""

from functools import lru_cache
from typing import Literal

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
    # `linear` is the original plan->research->reflect->synthesize pipeline.
    # `react` is the renewable-context, tool-integrated ReAct researcher.
    agent_engine: Literal["linear", "react"] = "react"
    max_search_results: int = 5

    # Legacy linear-engine knobs (unused by the react engine).
    max_research_iterations: int = 3
    max_subquestions: int = 5

    # React-engine knobs.
    max_rounds: int = 8  # max reason->act->reconstruct rounds before forced synthesis
    workspace_max_words: int = 400  # soft cap on the evolving workspace ("compressed memory")
    fetch_chars_limit: int = 6000  # truncate fetched page text fed as an observation
    synthesis_max_tokens: int = 4096  # cap on the final report (and citation pass)
    citation_pass: bool = True  # run a citation-validation pass after synthesis

    # Orchestrator (parallel subagents). When `orchestrator` is enabled, a lead
    # agent decomposes the query into up to `max_subagents` independent
    # sub-questions and runs a researcher loop for each in parallel.
    orchestrator: bool = False
    max_subagents: int = 3

    # Retrieval / browsing.
    browser_fetch_strategy: Literal["http_first", "always_browser"] = "http_first"

    # Test-time scaling.
    heavy_mode: bool = False
    heavy_rollouts: int = 3

    # Evaluation. Empty string -> use the packaged default benchmark.
    eval_dataset_path: str = ""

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
