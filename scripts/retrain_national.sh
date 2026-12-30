#!/usr/bin/env bash
# Second national search for XGBoost and the U-Net, with wider limits. The first results stay in folders ending in _1
set -euo pipefail
cd "$(dirname "$0")/.."
for folder in models/nacional data/processed/nacional assets/reporte_nacional; do
  [ -e "${folder}_1" ] || cp -r "$folder" "${folder}_1"
done
run() { .venv/bin/python -u scripts/run_all.py nacional --retrain --threads 8 "$@"; }
run --only models --models xgboost --minutes 45
run --only models comparison prediction report site --models unet --minutes 180
