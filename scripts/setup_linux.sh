#!/usr/bin/env bash
# Prepare this computer: packages, GPU check and tests. Usage: bash scripts/setup_linux.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
    echo "uv is missing. Install it and run this again:"
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env"
    exit 1
fi

echo "== disk"
free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
echo "$free_gb GB free (the national run needs about 45, the pilot about 8)"

group=(--no-group gpu --group cpu)
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
    group=()
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "no working NVIDIA driver (nvidia-smi); installing the CPU version"
fi

echo "== packages"
uv sync --frozen "${group[@]}"

echo "== device"
.venv/bin/python -c "from crec_urb.models.device import pick_device; print(*pick_device(), sep=': ')"

echo "== tests"
.venv/bin/python -m pytest -q

command -v latexmk >/dev/null || echo "note: latexmk is missing, so the report will be a .tex without its PDF"
echo
echo "Ready. Next:"
echo "  .venv/bin/python scripts/run_all.py zacatecas_guadalupe --minutes 5"
echo "  .venv/bin/python scripts/run_all.py nacional"
