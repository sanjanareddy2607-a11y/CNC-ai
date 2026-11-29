#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export MAMBA_ROOT_PREFIX="$ROOT_DIR/.render-mamba"

exec "$ROOT_DIR/.render-tools/bin/micromamba" run \
    --prefix "$ROOT_DIR/.render-env" \
    python -m uvicorn webapp.backend.app:app \
    --host 0.0.0.0 \
    --port "${PORT:-10000}"
