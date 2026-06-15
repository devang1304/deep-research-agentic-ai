# Setup Guide

This guide walks through setting up the project from scratch on Apple Silicon macOS.

## 1. Python environment

The project uses a `src`-layout package managed with [uv](https://docs.astral.sh/uv/) and a
project-local `.venv` (Python 3.12).

```bash
uv venv --python 3.12 --seed   # if .venv doesn't exist yet
source .venv/bin/activate
uv pip install -e ".[dev]"
```

## 2. Install Playwright browsers

The web-fetching tool uses headless Chromium:

```bash
playwright install chromium
```

## 3. Configure environment variables

Copy the example file and adjust as needed:

```bash
cp .env.example .env
```

See [configuration.md](configuration.md) for the full variable reference.

## 4. Local LLM (vllm-metal)

The project depends on [vllm-metal](https://github.com/vllm-project/vllm-metal), an
OpenAI-compatible local inference server built on MLX, for fully local LLM serving.

Install (already done if you followed the project setup) into this project's `.venv`:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm-metal/main/install.sh \
  | bash -s -- --with-vllm-rs
```

Start the server (reads `VLLM_MODEL` / port from `.env`):

```bash
./scripts/dev_serve_llm.sh
```

This serves an OpenAI-compatible API at `VLLM_BASE_URL` (default
`http://127.0.0.1:8000/v1`).

Default model: `mlx-community/Qwen2.5-7B-Instruct-4bit`. Any model from the
[vllm-metal supported models list](https://github.com/vllm-project/vllm-metal/blob/main/docs/supported_models.md)
can be used — set `VLLM_MODEL` accordingly.

## 5. Local web search (SearXNG)

A self-hosted [SearXNG](https://github.com/searxng/searxng) instance provides web search
results without any external API keys. It runs in Docker, via
[colima](https://github.com/abiosoft/colima) as a lightweight headless Docker runtime
(`brew install colima docker docker-compose`).

```bash
./scripts/dev_up.sh
```

This starts colima (if not already running) and brings up SearXNG at
`http://127.0.0.1:8888` (matches `SEARXNG_URL` in `.env.example`).

To stop SearXNG: `cd docker/searxng && docker compose down`. To stop colima entirely:
`colima stop`.

## 6. Ingest local documents (optional)

To include your own documents in research (local RAG):

```bash
deep-research ingest /path/to/docs --corpus my-notes
```

Supported formats: `.md`, `.txt`, `.html`/`.htm`, `.pdf`. Documents are chunked, embedded
locally with `sentence-transformers`, and stored in a persistent Chroma collection under
`CHROMA_PERSIST_DIR`.

## 7. Run a research query

CLI:

```bash
deep-research run "Your research question" --corpus my-notes
```

API server:

```bash
deep-research serve
curl -X POST http://127.0.0.1:8001/research \
  -H "Content-Type: application/json" \
  -d '{"query": "Your research question", "corpus": "my-notes"}'
```

## 8. Development workflow

```bash
ruff check .          # lint
ruff format .         # format
mypy src              # type-check
pytest -m "not integration"   # unit tests (no external services needed)
pytest -m integration         # full e2e (requires vllm-metal + SearXNG running)
```

Optionally install pre-commit hooks:

```bash
pre-commit install
```
