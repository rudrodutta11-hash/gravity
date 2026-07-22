#!/usr/bin/env bash
set -euo pipefail

MATCH_ID="2015213"
DESTINATION="${SKILLCORNER_DATA_ROOT:-data/skillcorner}"
MATCH_DIR="${DESTINATION}/matches/${MATCH_ID}"
BASE_URL="https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
MEDIA_BASE_URL="https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
TRACKING_FILE="${MATCH_DIR}/${MATCH_ID}_tracking_extrapolated.jsonl"
TRACKING_DOWNLOAD="${TRACKING_FILE}.part"

mkdir -p "${MATCH_DIR}"

curl --fail --location --retry 3 \
  "${BASE_URL}/matches/${MATCH_ID}/${MATCH_ID}_match.json" \
  --output "${MATCH_DIR}/${MATCH_ID}_match.json"

curl --fail --location --retry 3 \
  "${MEDIA_BASE_URL}/matches/${MATCH_ID}/${MATCH_ID}_tracking_extrapolated.jsonl" \
  --output "${TRACKING_DOWNLOAD}"

if head -n 1 "${TRACKING_DOWNLOAD}" | grep -q '^version https://git-lfs.github.com/spec/v1$'; then
  rm -f "${TRACKING_DOWNLOAD}"
  printf 'Tracking download returned a Git LFS pointer instead of match data.\n' >&2
  exit 1
fi

if [[ "$(wc -c < "${TRACKING_DOWNLOAD}")" -lt 1000000 ]]; then
  rm -f "${TRACKING_DOWNLOAD}"
  printf 'Tracking download is unexpectedly small; refusing to use it.\n' >&2
  exit 1
fi

mv "${TRACKING_DOWNLOAD}" "${TRACKING_FILE}"

curl --fail --location --retry 3 \
  "https://raw.githubusercontent.com/SkillCorner/opendata/master/LICENSE" \
  --output "${DESTINATION}/SKILLCORNER_LICENSE.txt"

printf 'Downloaded SkillCorner match %s to %s\n' "${MATCH_ID}" "${MATCH_DIR}"
