#!/usr/bin/env bash
# Download and station-extract every data set used in the study.
#
# Required environment variables:
#   WN3_BILLING_PROJECT  Google Cloud project billed for the Requester Pays Zarr archive
#   EE_PROJECT           Earth Engine project
# Optional:
#   PYTHON_BIN (python3), DATA_ROOT (./data), YEAR (2026), CYCLE (12),
#   SMN_DATE_CONVENTION (ending), SMN_OBSERVATION_HOUR (8),
#   GFS_START_DATE (YEAR-01-01), GFS_END_DATE (YEAR-12-31), EE_CREDENTIALS_PATH
#
# Every step is resumable: rerun the script after an interruption.

set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
data_root="${DATA_ROOT:-$repo/data}"
year="${YEAR:-2026}"
matching=(
  --year "$year"
  --cycle "${CYCLE:-12}"
  --smn-date-convention "${SMN_DATE_CONVENTION:-ending}"
  --smn-observation-hour "${SMN_OBSERVATION_HOUR:-8}"
  --smn-root "$data_root/smn"
  --kmz "$data_root/EstacionesClimatologicas.kmz"
)

: "${WN3_BILLING_PROJECT:?set WN3_BILLING_PROJECT}"
: "${EE_PROJECT:?set EE_PROJECT}"

echo "[1/5] SMN daily files"
"$python_bin" "$repo/download/download_smn.py" --kmz "$data_root/EstacionesClimatologicas.kmz" \
  --output "$data_root/smn" || [[ $? -eq 2 ]]   # exit code 2: some files failed; rerun to retry

echo "[2/5] WN3 64-member ensemble (Zarr, Requester Pays)"
"$python_bin" "$repo/download/download_wn3_ensemble.py" "${matching[@]}" \
  --billing-project "$WN3_BILLING_PROJECT" --data-output "$data_root/wn3_ensemble"

echo "[3/5] WN3 percentile sums (Earth Engine)"
"$python_bin" "$repo/download/download_wn3_percentiles.py" "${matching[@]}" \
  --project "$EE_PROJECT" --data-output "$data_root/wn3_percentiles"

echo "[4/5] GFS APCP 0-H (NOAA Open Data, byte ranges)"
"$python_bin" "$repo/download/download_gfs.py" all "${matching[@]}" \
  --data-output "$data_root/gfs" \
  --start-date "${GFS_START_DATE:-$year-01-01}" --end-date "${GFS_END_DATE:-$year-12-31}"

echo "[5/5] Illustrative WN3 field (sum of hourly p90, 1-72 h)"
"$python_bin" "$repo/download/download_wn3_cell_field.py" --project "$EE_PROJECT" \
  --init-utc "${CELL_FIELD_INIT_UTC:-2026-09-22T12:00:00Z}" --horizon 72 --band p90

echo "DOWNLOADS COMPLETE: $data_root"
