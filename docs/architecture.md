# Architecture

## Overview

The system is a LangGraph state machine that orchestrates a local LLM, a self-hosted web
search engine, a local headless browser, and a local vector store to produce a cited
research report.

## Components

### LLM layer (`src/deep_research/llm/`)

- `client.py` — `LLMClient` wraps the `openai` SDK pointed at a local
  [vllm-metal](https://github.com/vllm-project/vllm-metal) server (OpenAI-compatible
  `/v1/chat/completions`). Provides `chat()` and `stream_chat()`.
- `embeddings.py` — `EmbeddingClient` wraps a local `sentence-transformers` model for
  document/query embeddings used by the local RAG store.

### Tools (`src/deep_research/tools/`)

- `web_search.py` — `WebSearchClient` queries a local [SearXNG](https://github.com/searxng/searxng)
  instance's JSON API (`/search?format=json`).
- `browser.py` — `fetch_page_text(url)` launches headless Chromium via Playwright,
  loads the page, and extracts the main content with `trafilatura`.
- `local_rag.py` — `retrieve(query, corpus, k)` embeds the query and runs a similarity
  search against a Chroma collection.

### Ingestion (`src/deep_research/ingestion/`)

- `loader.py` — walks a directory of `.md/.txt/.html/.pdf` files, chunks text into
  overlapping windows, embeds each chunk, and upserts into a named Chroma collection
  ("corpus").
- `vectorstore.py` — manages the persistent Chroma client/collections
  (`CHROMA_PERSIST_DIR`).

### Agent (`src/deep_research/agents/`)

`graph.py` compiles a `StateGraph[ResearchState]` with the following flow:

```
plan -> research -> reflect --(continue)--> research
                        |
                        '--(done)--> synthesize -> END
```

- **`plan_node`**: asks the LLM to decompose the query into up to
  `MAX_SUBQUESTIONS` sub-questions.
- **`research_node`**: pops the next pending sub-question and gathers evidence from
  (a) the local corpus via `local_rag.retrieve`, if specified, and (b) the web via
  `web_search.search` + `browser.fetch_page_text`. Findings accumulate in
  `state["findings"]` (list reducer).
- **`reflect_node`**: asks the LLM whether the findings are sufficient
  (`CONTINUE`/`DONE`), bounded by `MAX_RESEARCH_ITERATIONS`.
- **`synthesize_node`**: asks the LLM to write a cited markdown report from all
  findings.

`ResearchState` (in `state.py`) is the shared TypedDict threaded through every node.

### API (`src/deep_research/api/`)

FastAPI app (`main.py`) exposing:

- `GET /healthz` — liveness check.
- `POST /research` — runs the full graph synchronously, returns the report + sources.
- `POST /research/stream` — streams newline-delimited JSON of each graph step as it
  executes (`graph.stream`).
- `POST /ingest` — ingest a local directory into a named corpus.

### CLI (`src/deep_research/cli/`)

Typer app exposing `run`, `ingest`, and `serve` commands (see [setup.md](setup.md)).

## Data flow for a single research run

1. User submits a query (CLI `run` or `POST /research`), optionally naming a `corpus`.
2. `plan_node` decomposes it into sub-questions.
3. For each sub-question (up to `MAX_RESEARCH_ITERATIONS` loops):
   - Local corpus chunks are retrieved (if `corpus` given).
   - SearXNG is queried for web results; each result page is fetched and its main
     content extracted.
   - All evidence is appended to `findings`.
   - `reflect_node` decides whether to continue researching.
4. `synthesize_node` produces the final markdown report, citing sources inline.
