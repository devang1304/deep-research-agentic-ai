# Deep Research Agentic AI

A fully local, production-grade **deep research agent**. Given a question, it plans
sub-questions, researches them using a local headless browser + self-hosted web search and/or
your own local documents, reflects on whether it has enough information, and synthesizes a
cited markdown report — all running on-device via [vLLM Metal](https://github.com/vllm-project/vllm-metal)
on Apple Silicon. No cloud LLM or paid search API required.

## Architecture

```
        ┌──────────────────────────────────────────────────────────┐
        │                  ReAct research engine                     │
        │                                                            │
   q ─► │  plan ─► react_step ─► tool ─► reconstruct ──(loop)─┐      │
        │             ▲   (reason)  (search/   (fold into     │      │
        │             │             fetch/      workspace,    │      │
        │             └─────────────retrieve)   drop raw obs)─┘      │
        │                              │ (finish / round cap)        │
        │                              ▼                             │
        │                  synthesize ─► citation ─► report          │
        └──────────────────────────────────────────────────────────┘
                       │                    │
                       ▼                    ▼
            ┌────────────────────┐  ┌──────────────────────┐
            │  Web research       │  │ Local document RAG   │
            │  - SearXNG (search)  │  │ - Chroma vector store │
            │  - HTTP/Playwright   │  │ - sentence-transformers│
            └────────────────────┘  └──────────────────────┘
                       │
                       ▼
            ┌────────────────────────────┐
            │ vLLM Metal (local LLM)       │
            │ OpenAI-compatible API         │
            └────────────────────────────┘
```

- **Orchestration**: [LangGraph](https://github.com/langchain-ai/langgraph). The default
  `react` engine keeps an evolving, bounded workspace (renewable context) and interleaves
  reasoning with tool use; an optional orchestrator fans research out to parallel subagents.
  A legacy `linear` engine (`plan → research → reflect → synthesize`) is retained for A/B.
- **LLM**: [vllm-metal](https://github.com/vllm-project/vllm-metal), served locally via an
  OpenAI-compatible API.
- **Web search**: self-hosted [SearXNG](https://github.com/searxng/searxng) (Docker).
- **Web fetching**: local headless Chromium via [Playwright](https://playwright.dev/) +
  [trafilatura](https://trafilatura.readthedocs.io/) for content extraction.
- **Local RAG**: [Chroma](https://www.trychroma.com/) persistent vector store +
  `sentence-transformers` embeddings.
- **Interfaces**: FastAPI server + Typer CLI.

See [docs/architecture.md](docs/architecture.md) for more detail.

## Quickstart

### 1. Prerequisites

- macOS on Apple Silicon (M-series).
- Python 3.12 (managed via the project's `.venv`, created with [uv](https://docs.astral.sh/uv/)).
- [Docker](https://www.docker.com/) (for SearXNG).
- [Rust](https://rustup.rs/) (only needed if rebuilding `vllm-rs`).

### 2. Install dependencies

```bash
source .venv/bin/activate
uv pip install -e ".[dev]"
playwright install chromium
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env as needed (model name, ports, etc.)
```

### 4. Start the local services

```bash
# Terminal 1: local SearXNG search engine
cd docker/searxng && docker compose up -d

# Terminal 2: local LLM server (vllm-metal)
./scripts/dev_serve_llm.sh
```

### 5. Ingest local documents (optional)

```bash
deep-research ingest ./my-notes --corpus notes
```

### 6. Run a research query

```bash
deep-research run "What are the latest approaches to on-device LLM inference?" --corpus notes

# Harder, multi-part questions benefit from parallel subagents:
ORCHESTRATOR=true deep-research run "Compare on-device LLM inference on Apple Silicon vs NVIDIA Jetson."
```

### 7. Or run the API server

```bash
deep-research serve
# POST http://127.0.0.1:8001/research  {"query": "...", "corpus": "notes"}
```

### 8. Evaluate / compare engines (LLM-as-judge)

```bash
deep-research eval --engine react            # score the default engine on the packaged benchmark
deep-research eval --engine linear           # A/B against the legacy engine
deep-research eval --engine react --orchestrator --limit 3 -o eval.json
```

## Documentation

- [Architecture](docs/architecture.md)
- [Setup guide](docs/setup.md)
- [Configuration reference](docs/configuration.md)

## Development

```bash
ruff check .
mypy src
pytest -m "not integration"
```

Integration tests require a running vllm-metal server and SearXNG instance:

```bash
pytest -m integration
```

## License

[MIT](LICENSE)
