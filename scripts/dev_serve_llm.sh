#!/usr/bin/env bash
# Start a local vllm-metal OpenAI-compatible server using settings from .env.
#
# Usage: ./scripts/dev_serve_llm.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# Load .env if present
if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

VLLM_MODEL="${VLLM_MODEL:-mlx-community/Qwen2.5-7B-Instruct-4bit}"
VLLM_PORT="${VLLM_PORT:-8000}"

# VLLM_API_KEY in .env configures *our* OpenAI client (deep_research.config),
# but vllm itself also reads VLLM_API_KEY and, if set, requires it as a bearer
# token on every request. Unset it so the local server runs unauthenticated.
unset VLLM_API_KEY

source "$ROOT_DIR/.venv/bin/activate"
export PATH="$HOME/.cargo/bin:$PATH"

echo "Starting vllm-metal server for model: $VLLM_MODEL (port $VLLM_PORT)"
# The Rust frontend (VLLM_USE_RUST_FRONTEND=1) auto-selects a "qwen3" reasoning
# parser for Qwen2.x models, which fails because the tokenizer has no <think>
# delimiter. The pure-Python frontend doesn't have this issue.
vllm serve "$VLLM_MODEL" --port "$VLLM_PORT"
