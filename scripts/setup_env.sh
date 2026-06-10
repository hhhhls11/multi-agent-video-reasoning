#!/usr/bin/env bash
set -euo pipefail

python -m pip install --upgrade pip
python -m pip install -e ".[video,data]"

cat <<'MSG'
Environment setup complete.

Before running experiments, configure dataset/model paths through environment variables:
  MODEL_NAME_OR_PATH, MODEL_PATH, DATASET_NAME, DATASET_JSON, CLASSIFIER_MODEL_DIR, DATASET_FILE, DATASET_DIR, OUTPUT_DIR
MSG
