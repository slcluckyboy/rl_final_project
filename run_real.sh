#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-.venv/bin/python}"
CSV="${1:-data/btcusdt_1h.csv}"
OUT="${OUT:-results_reproduction}"
STEPS="${STEPS:-30000}"
SOURCE="${DATA_SOURCE:-User-supplied BTCUSDT spot OHLCV}"

GAP_OPTIONS=()
if [[ "$CSV" == "data/btcusdt_1h.csv" ]]; then
  if [[ ! -f "$CSV" ]]; then
    "$PYTHON" download_data.py --output "$CSV"
  fi
  SOURCE="${DATA_SOURCE:-Binance Vision BTCUSDT Spot 1h, SHA-256 verified}"
  GAP_OPTIONS=(--allow-training-gaps)
elif [[ ! -f "$CSV" ]]; then
  printf 'CSV not found: %s\n' "$CSV" >&2
  exit 1
fi

"$PYTHON" -m unittest test_env -v
"$PYTHON" -u experiment.py --csv "$CSV" --source "$SOURCE" --device cpu \
  --steps "$STEPS" --seeds 42 123 2024 --out "$OUT" "${GAP_OPTIONS[@]+"${GAP_OPTIONS[@]}"}"
