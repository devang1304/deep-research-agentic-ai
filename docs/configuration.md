# Configuration Reference

All configuration is loaded from environment variables (or a `.env` file in the project
root) via `deep_research.config.Settings` (pydantic-settings). Copy `.env.example` to
`.env` and adjust as needed.

| Variable                  | Default                                       | Description |
| -------------------------- | ---------------------------------------------- | ----------- |
| `VLLM_BASE_URL`            | `http://127.0.0.1:8000/v1`                     | Base URL of the local vllm-metal OpenAI-compatible server. |
| `VLLM_MODEL`               | `mlx-community/Qwen2.5-7B-Instruct-4bit`       | Model name passed to the chat completions API. Must match the model served by vllm-metal. |
| `VLLM_API_KEY`             | `not-needed`                                   | API key sent to the LLM server (vllm-metal does not require one, but the OpenAI SDK requires a non-empty value). |
| `EMBEDDING_MODEL`          | `sentence-transformers/all-MiniLM-L6-v2`       | Local sentence-transformers model used to embed documents and queries for RAG. |
| `SEARXNG_URL`              | `http://127.0.0.1:8888`                        | Base URL of the local SearXNG instance used for web search. |
| `CHROMA_PERSIST_DIR`       | `./data/chroma`                                | Filesystem path where the Chroma vector store persists data. |
| `MAX_RESEARCH_ITERATIONS`  | `3`                                             | Maximum number of research/reflect loops before forcing synthesis. |
| `MAX_SEARCH_RESULTS`       | `5`                                             | Maximum number of web search results fetched per sub-question. |
| `MAX_SUBQUESTIONS`         | `5`                                             | Maximum number of sub-questions the planner can produce. |
| `API_HOST`                 | `127.0.0.1`                                    | Host the FastAPI server binds to. |
| `API_PORT`                 | `8001`                                         | Port the FastAPI server binds to. |
| `CORS_ORIGINS`             | `["http://localhost:3000"]`                    | JSON list of allowed CORS origins for the API. |
| `LOG_LEVEL`                | `INFO`                                         | Root logging level (e.g. `DEBUG`, `INFO`, `WARNING`). |

## Notes

- `Settings` is cached via `get_settings()` (`lru_cache`) — restart the process after
  changing `.env`.
- `VLLM_MODEL` must be a model vllm-metal has loaded; mismatches will cause
  `404`/`400` errors from the chat completions endpoint.
- `CHROMA_PERSIST_DIR` is created on first use; it is git-ignored.
