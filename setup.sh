#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
"$PYTHON_BIN" -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m compileall -q src scripts
python -c 'import dvlt; from dvlt.model.dvlt.pvgt_reconstruction import install; print("PGeoLoop environment ready")'
