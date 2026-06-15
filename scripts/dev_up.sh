#!/usr/bin/env bash
# Bring up local development dependencies for the deep research agent:
#   - colima (Docker runtime) + SearXNG container
#
# Usage: ./scripts/dev_up.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if ! colima status >/dev/null 2>&1; then
  echo "Starting colima (Docker runtime)..."
  colima start
fi

echo "Starting SearXNG..."
cd "$ROOT_DIR/docker/searxng"
docker compose up -d

echo "SearXNG running at http://127.0.0.1:8888"
echo "Start the LLM server separately with: ./scripts/dev_serve_llm.sh"
