#!/usr/bin/env bash
# Print Midland pilot instructions and create directories.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python -m pip install -e ".[dev]" -q
awd-tx setup-dirs
awd-tx rrc-instructions --county midland

echo ""
echo "After placing well329.zip, run:"
echo "  awd-tx pilot --county midland"
