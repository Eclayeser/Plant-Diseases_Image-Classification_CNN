#!/usr/bin/env bash
set -euo pipefail

# SGP-5: Local deployment launcher
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="$ROOT/.venv/bin/python"

# Verify Python environment.
if [[ ! -x "$PYTHON" ]]; then
    echo "Error: Python environment not found."
    echo "Run deployment/setup_and_run.sh first."
    exit 1
fi

# Download the models pinned in deployment/model.lock.json (quick when cached).
if ! "$PYTHON" -m scripts.fetch_models_from_clearml; then
    echo "Error: model download failed. Check your ClearML credentials (clearml.conf)."
    exit 1
fi

# Download the example images pinned in deployment/class_examples.lock.json.
if ! "$PYTHON" -m scripts.fetch_class_examples_from_clearml; then
    echo "Error: example image download failed. Check your ClearML credentials (clearml.conf)."
    exit 1
fi

echo "Starting local deployment..."

exec "$PYTHON" -m app.app
