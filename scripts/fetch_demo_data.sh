#!/usr/bin/env bash
set -euo pipefail

MATCH_ID="2015213"
DESTINATION="${SKILLCORNER_DATA_ROOT:-data/skillcorner}"
MATCH_DIR="${DESTINATION}/matches/${MATCH_ID}"
BASE_URL="https://raw.githubusercontent.com/SkillCorner/opendata/master/data"

mkdir -p "${MATCH_DIR}"

curl --fail --location --retry 3 \
  "${BASE_URL}/matches/${MATCH_ID}/${MATCH_ID}_match.json" \
  --output "${MATCH_DIR}/${MATCH_ID}_match.json"

curl --fail --location --retry 3 \
  "${BASE_URL}/matches/${MATCH_ID}/${MATCH_ID}_tracking_extrapolated.jsonl" \
  --output "${MATCH_DIR}/${MATCH_ID}_tracking_extrapolated.jsonl"

curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/SkillCorner/opendata/master/LICENSE" \
  --output "${DESTINATION}/SKILLCORNER_LICENSE.txt"

printf 'Downloaded SkillCorner match %s to %s\n' "${MATCH_ID}" "${MATCH_DIR}"

