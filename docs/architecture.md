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
  instance's JSON API (`/search?format=json`), then applies source-quality heuristics
  (boost authoritative/primary domains, demote content farms, cap per-domain results).
- `browser.py` — `fetch_page_text(url)` fetches a page and extracts main content with
  `trafilatura`. It tries a fast HTTP client first (`http_first`) and falls back to a
  **pooled** headless Chromium (one instance reused across calls, not launched per URL).
- `local_rag.py` — `retrieve(query, corpus, k)` embeds the query and runs a similarity
  search against a Chroma collection.

### Ingestion (`src/deep_research/ingestion/`)

- `loader.py` — walks a directory of `.md/.txt/.html/.pdf` files, chunks text into
  overlapping windows, embeds each chunk, and upserts into a named Chroma collection
  ("corpus").
- `vectorstore.py` — manages the persistent Chroma client/collections
  (`CHROMA_PERSIST_DIR`).

### Agent (`src/deep_research/agents/`)

The agent ships with two engines, selected by `AGENT_ENGINE`. `ResearchState` (in
`state.py`) is the shared TypedDict threaded through every node.

#### React engine (default, `AGENT_ENGINE=react`)

The default engine is a **renewable-context, tool-integrated ReAct researcher**. Instead
of accumulating raw page text, it keeps an evolving `workspace` (compressed memory) and
discards raw observations each round, so the reasoning context stays bounded regardless of
how long it researches (the "context as a renewable resource" pattern).

```
plan -> react_step -> tool -> reconstruct --(loop)--> react_step
                          |                                |
                          '--(finish / round cap)--> synthesize -> citation -> END
```

- **`react_plan_node`**: seeds the workspace (open questions) and counters.
- **`react_step_node`**: reasons over the workspace and emits one JSON action
  (`search` / `fetch` / `retrieve` / `finish`). A guard forbids `finish` before any
  evidence is gathered, so the agent always grounds its answer.
- **`tool_node`**: executes the action (reusing `web_search`, `browser`, `local_rag`),
  returning a raw observation and compact `SourceRef`s (deduped by URL via a reducer).
- **`reconstruct_node`**: folds the observation into the bounded `workspace`, then
  discards the raw text — the renewable-context step.
- **`synthesize_workspace_node`**: writes the report from the workspace + source registry.
- **`citation_node`** (`citation.py`): an editor pass that validates citations and
  deterministically strips any link whose URL was never actually retrieved.

#### Orchestrator (parallel subagents, `ORCHESTRATOR=true`)

A lead agent (`orchestrator.py`) decomposes the query into up to `MAX_SUBAGENTS`
independent sub-questions and runs a researcher loop for each **in parallel** (LangGraph
`Send` map; concurrent calls batch on the single vllm server), then merges their
workspaces/sources and does one consolidated lead synthesis + citation pass.

#### Heavy mode (test-time scaling, `HEAVY_MODE=true`)

`heavy.py` runs `HEAVY_ROLLOUTS` parallel researcher rollouts of the same query and
consolidates across them — trading tokens for quality on hard queries.

#### Linear engine (legacy, `AGENT_ENGINE=linear`)

The original `plan -> research -> reflect -> synthesize` pipeline, retained for A/B
comparison in the eval harness. Note its breadth (sub-questions) and depth (iterations)
are coupled, so it effectively researches `min(MAX_SUBQUESTIONS, MAX_RESEARCH_ITERATIONS)`
sub-questions.

### Evaluation (`src/deep_research/eval/`)

A local, model-independent harness to measure quality and A/B the engines on-device:

- `dataset.py` — loads the benchmark (`datasets/default.json`) and can generate synthetic
  questions from a local corpus (no RL).
- `judge.py` — an LLM-as-judge scoring each report 0–1 on factual accuracy, citation
  accuracy, completeness, and source quality (end-state evaluation).
- `run.py` — runs the configured engine over the dataset and reports per-dimension and
  aggregate scores. Exposed as `deep-research eval --engine {linear,react} [--orchestrator]`.

### API (`src/deep_research/api/`)

FastAPI app (`main.py`) exposing:

- `GET /healthz` — liveness check.
- `POST /research` — runs the full graph synchronously, returns the report + sources.
- `POST /research/stream` — streams newline-delimited JSON of each graph step as it
  executes (`graph.stream`).
- `POST /ingest` — ingest a local directory into a named corpus.

### CLI (`src/deep_research/cli/`)

Typer app exposing `run`, `ingest`, `eval`, and `serve` commands (see [setup.md](setup.md)).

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

## Frontier techniques adopted (and the out-of-scope training track)

This system deliberately adopts the *inference-time* techniques used by SOTA deep research
agents (OpenAI Deep Research, Anthropic's multi-agent researcher, Tongyi DeepResearch),
chosen so the whole stack stays 100% local with an off-the-shelf instruct model:

| Tension | Technique | Where |
|---|---|---|
| Breadth vs. context window | Renewable context (reconstructed workspace) + parallel subagents | `nodes.py` (`reconstruct_node`), `orchestrator.py` |
| Depth vs. error-compounding | Tool-integrated ReAct loop, rounds decoupled from breadth | `nodes.py`, `graph.py` |
| Retrieval vs. noise | Source-quality ranking, browser pooling, HTTP fast path | `web_search.py`, `browser.py` |
| Faithfulness vs. fluency | Separate citation/validation pass | `citation.py` |
| Cost vs. quality | Scale-to-complexity subagents, optional heavy mode | `orchestrator.py`, `heavy.py` |
| Measurement | LLM-as-judge eval harness | `eval/` |

**Out of scope — the training track.** The single biggest frontier lever is *not*
architectural: it is end-to-end reinforcement learning on browsing trajectories (GRPO with
verifiable/outcome rewards and retrieved-token masking, e.g. Search-R1 / DeepResearcher /
Tongyi), preceded by agentic mid-training and fed by a synthetic-data flywheel. That
requires GPU clusters and is **not implemented here**. The local `eval/` harness (and the
synthetic question generator in `eval/dataset.py`) are the on-device measurement and data
substrate that such a training pipeline would later consume.
