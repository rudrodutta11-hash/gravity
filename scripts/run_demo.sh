#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON:-python}"
DATA_ROOT="${SKILLCORNER_DATA_ROOT:-data/skillcorner}"
OUTPUT_DIR="${DEMO_OUTPUT:-outputs/demo}"
TRACKING_FILE="${DATA_ROOT}/matches/2015213/2015213_tracking_extrapolated.jsonl"
export MPLCONFIGDIR="${MPLCONFIGDIR:-outputs/.matplotlib}"
mkdir -p "${MPLCONFIGDIR}"

if [[ ! -f "${TRACKING_FILE}" ]]; then
  printf 'Demo data is missing. Run ./scripts/fetch_demo_data.sh first, or set SKILLCORNER_DATA_ROOT.\n' >&2
  exit 1
fi

"${PYTHON_BIN}" run_analysis.py \
  --provider skillcorner \
  --skillcorner-root "${DATA_ROOT}" \
  --match-id 2015213 \
  --player-id 38673 \
  --output "${OUTPUT_DIR}" \
  --demo-media \
  --compact-output
