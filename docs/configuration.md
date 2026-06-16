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
| `AGENT_ENGINE`             | `react`                                        | Research engine: `react` (renewable-context ReAct, default) or `linear` (legacy plan→research→reflect→synthesize). |
| `MAX_SEARCH_RESULTS`       | `5`                                             | Maximum number of web search results fetched per query. |
| `MAX_ROUNDS`               | `8`                                             | (react) Max reason→act→reconstruct rounds before forced synthesis. |
| `WORKSPACE_MAX_WORDS`      | `400`                                          | (react) Soft cap on the evolving workspace ("compressed memory"). |
| `FETCH_CHARS_LIMIT`        | `6000`                                         | (react) Truncation applied to fetched page text used as an observation. |
| `SYNTHESIS_MAX_TOKENS`     | `4096`                                         | Max tokens for the final report (and the citation pass). |
| `CITATION_PASS`            | `true`                                         | (react) Run a citation-validation pass after synthesis. |
| `ORCHESTRATOR`             | `false`                                        | (react) Decompose into parallel subagents (orchestrator-worker). |
| `MAX_SUBAGENTS`            | `3`                                            | (react) Max parallel subagents when the orchestrator is enabled. |
| `BROWSER_FETCH_STRATEGY`   | `http_first`                                   | `http_first` (HTTP then browser fallback) or `always_browser`. |
| `HEAVY_MODE`               | `false`                                        | (react) Test-time scaling: run several rollouts and consolidate. |
| `HEAVY_ROLLOUTS`           | `3`                                            | (react) Number of parallel rollouts in heavy mode. |
| `EVAL_DATASET_PATH`        | _(empty → packaged)_                           | Path to a benchmark JSON for `deep-research eval`. |
| `MAX_RESEARCH_ITERATIONS`  | `3`                                             | (linear only) Max research/reflect loops before forcing synthesis. |
| `MAX_SUBQUESTIONS`         | `5`                                             | (linear only) Max sub-questions the planner can produce. |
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
