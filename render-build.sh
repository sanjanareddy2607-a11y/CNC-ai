#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

export MAMBA_ROOT_PREFIX="$ROOT_DIR/.render-mamba"

mkdir -p "$ROOT_DIR/.render-tools"

MICROMAMBA="$ROOT_DIR/.render-tools/bin/micromamba"
ENV_PREFIX="$ROOT_DIR/.render-env"

if [ ! -x "$MICROMAMBA" ]; then
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xvj -C "$ROOT_DIR/.render-tools"
fi

echo "Creating Python 3.10 environment with OpenCASCADE..."

"$MICROMAMBA" create --yes \
    --prefix "$ENV_PREFIX" \
    --channel conda-forge \
    --strict-channel-priority \
    python=3.10.22 \
    pythonocc-core=8.0.1.2 \
    pip

echo "Installing CPU-only PyTorch..."

"$MICROMAMBA" run --prefix "$ENV_PREFIX" \
    python -m pip install --no-cache-dir \
    --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch==2.14.1"

echo "Installing CNC-AI requirements..."

"$MICROMAMBA" run --prefix "$ENV_PREFIX" \
    python -m pip install --no-cache-dir -r requirements.txt

echo "Verifying essential dependencies..."

"$MICROMAMBA" run --prefix "$ENV_PREFIX" python -c \
    "import fastapi, torch, torch_geometric; from OCC.Core.STEPControl import STEPControl_Reader; print('FastAPI:', fastapi.__version__); print('Torch:', torch.__version__); print('PyG:', torch_geometric.__version__); print('OpenCASCADE: OK')"

echo "CNC-AI Render build completed."
