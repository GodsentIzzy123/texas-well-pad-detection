#!/usr/bin/env bash
# Clone the official Alberta Wells Dataset codebase (baselines + training scripts).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/Alberta_Wells_Dataset"

if [[ -d "$DEST/.git" ]]; then
  echo "AWD already present at $DEST"
  exit 0
fi

mkdir -p "$ROOT/third_party"
git clone --depth 1 https://github.com/RolnickLab/Alberta_Wells_Dataset.git "$DEST"
echo "Cloned AWD to $DEST"
echo "Next: follow $DEST/README.md to download Zenodo data and reproduce a baseline checkpoint."
echo "Dataset page: https://zenodo.org/records/13743323"
echo "Paper: https://arxiv.org/abs/2410.09032"
