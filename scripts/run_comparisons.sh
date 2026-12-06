#!/usr/bin/env bash
# Score the three forecast products, run the paired comparisons and write
# every figure and LaTeX fragment used by the manuscript.
#
# Optional environment variables:
#   PYTHON_BIN (python3), DATA_ROOT (./data), RESULTS_ROOT (./results),
#   PAPER_ROOT (./paper; figures/ and generated/ are written there), YEAR (2026),
#   REPLICATES (2000), MUNICIPALITIES (data/municipalities/mex_admin2.shp),
#   AVAILABILITY_END_DATE (last day of the availability figure), SKIP_MAPS (0/1),
#   ALLOW_INCOMPLETE (0/1)

set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${PYTHON_BIN:-python3}"
data_root="${DATA_ROOT:-$repo/data}"
results="${RESULTS_ROOT:-$repo/results}"
paper="${PAPER_ROOT:-$repo/paper}"
year="${YEAR:-2026}"
replicates="${REPLICATES:-2000}"
figures=(--figure-output "$paper/figures" --latex-output "$paper/generated" --year "$year")
maps=()
[[ "${SKIP_MAPS:-0}" == "1" ]] && maps=(--skip-maps)
incomplete=()
[[ "${ALLOW_INCOMPLETE:-0}" == "1" ]] && incomplete=(--allow-incomplete)
run() { echo; echo "== $*"; "$python_bin" "$@"; }

run "$repo/comparisons/score_wn3_ensemble.py" --data-root "$data_root/wn3_ensemble" \
  --output-root "$results/wn3_ensemble" ${incomplete[@]+"${incomplete[@]}"}
run "$repo/comparisons/score_wn3_percentiles.py" --data-root "$data_root/wn3_percentiles" \
  --output-root "$results/wn3_percentiles" ${incomplete[@]+"${incomplete[@]}"}
run "$repo/comparisons/score_gfs.py" --data-root "$data_root/gfs" --output-root "$results/gfs" ${incomplete[@]+"${incomplete[@]}"}
run "$repo/comparisons/bootstrap_wn3_ensemble.py" --results-root "$results/wn3_ensemble" \
  --latex-output "$paper/generated" --replicates "$replicates"
run "$repo/comparisons/compare_ensemble_vs_percentiles.py" --ensemble-results "$results/wn3_ensemble" \
  --percentile-data-root "$data_root/wn3_percentiles" --output-root "$results/ensemble_vs_percentiles" "${figures[@]}"
run "$repo/comparisons/compare_gfs_wn3.py" --gfs-data-root "$data_root/gfs" \
  --wn3-pair-cases "$results/ensemble_vs_percentiles/cases.csv.gz" --output-root "$results/gfs_vs_wn3" \
  --bootstrap-replicates "$replicates" "${figures[@]}"
run "$repo/comparisons/supplementary_analysis.py" --gfs-wn3-cases "$results/gfs_vs_wn3/cases.csv.gz" \
  --pair-cases "$results/ensemble_vs_percentiles/cases.csv.gz" \
  --ensemble-diagnostics "$results/wn3_ensemble/case_diagnostics.csv.gz" \
  --output-root "$results/supplementary" --bootstrap-replicates "$replicates" "${figures[@]}"
run "$repo/comparisons/figures_wn3_ensemble.py" --results-root "$results/wn3_ensemble" \
  --kmz "$data_root/EstacionesClimatologicas.kmz" "${figures[@]}" ${maps[@]+"${maps[@]}"}
run "$repo/comparisons/figures_wn3_percentiles.py" --results-root "$results/wn3_percentiles" \
  --kmz "$data_root/EstacionesClimatologicas.kmz" "${figures[@]}" ${maps[@]+"${maps[@]}"}
observation_end=()
[[ -n "${AVAILABILITY_END_DATE:-}" ]] && observation_end=(--end-date "$AVAILABILITY_END_DATE")
run "$repo/comparisons/figures_observations.py" --smn-root "$data_root/smn" \
  --kmz "$data_root/EstacionesClimatologicas.kmz" --paired-stations "$results/gfs_vs_wn3/cases.csv.gz" \
  --output-root "$results/observations" "${figures[@]}" ${maps[@]+"${maps[@]}"} ${observation_end[@]+"${observation_end[@]}"}

field="$(ls "$data_root"/wn3_cell_field/*.npz 2>/dev/null | head -n 1 || true)"
municipalities="${MUNICIPALITIES:-$data_root/municipalities/mex_admin2.shp}"
if [[ -n "$field" && -f "$municipalities" ]]; then
  run "$repo/comparisons/figure_cell_by_cell.py" --field "$field" --municipalities "$municipalities" \
    --figure-output "$paper/figures"
else
  echo "Skipping the cell-by-cell figure (field or municipal shapefile not found)."
fi

echo
echo "COMPARISONS COMPLETE"
echo "  results: $results"
echo "  figures: $paper/figures"
echo "  LaTeX:   $paper/generated"
