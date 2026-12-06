# Station-based verification of probabilistic precipitation forecasts over Mexico

Code that accompanies the article *Station-Based Verification of Probabilistic
Precipitation Forecasts over Mexico* (J. Salas, M. Zea Ortiz, R. Rojas, Y. Ruiz
and G. Avila). It downloads the forecasts and the rain-gauge observations,
pairs them at every station, scores them and writes every figure and LaTeX
table fragment used in the manuscript.

Three forecast products are verified against daily totals from the
climatological network of Mexico's Servicio Meteorológico Nacional (SMN), all
initialized at **12 UTC**:

| Product | Source | Grid | Accumulation over lead hours 1..H |
|---|---|---|---|
| WN3 accumulated members | WeatherNext 3 Zarr archive on Google Cloud Storage (64 members) | 0.1° | hourly values summed member by member |
| WN3 percentile sum | WeatherNext 3 Earth Engine collection (hourly mean and p10–p90) | 0.1° | each hourly percentile summed (comonotonic approximation) |
| GFS | NOAA Open Data Dissemination (AWS), GFS v16 | 0.25° | GRIB2 running total `APCP` 0–H |

Horizons are H = 24, 48, 72 and 96 h. The forecast total over hours 1..H is
compared with the sum of H/24 consecutive SMN daily totals.

## Repository layout

```
forecasting/
├── wn3smn/          shared library (SMN parsing, temporal matching, scores, I/O, plotting)
├── download/        data acquisition and extraction at the stations
├── comparisons/     scoring, paired comparisons, bootstrap, figures and LaTeX fragments
├── scripts/         run_downloads.sh and run_comparisons.sh (whole workflow)
├── tests/           unit tests and an end-to-end run on synthetic data
└── data/            EstacionesClimatologicas.kmz (official SMN station catalogue);
                     downloaded data are written here and are not tracked by git
```

The two stages communicate only through files. The download stage writes one
case table per initialization (`data/<product>/cases/cases_YYYYMMDDT1200Z.csv.gz`)
with the station, the observation, the forecast and the exact observation and
forecast windows. The comparison stage reads these tables and never accesses
the network.

## Installation

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-download.txt    # download stage
pip install -r requirements-analysis.txt    # comparison stage
pip install -e .                            # optional; scripts also run without it
```

`eccodes` (GRIB decoding) needs the ecCodes library. If `pip install eccodes`
cannot find it, use conda-forge: `conda install -c conda-forge eccodes python-eccodes`.
Station maps need `cartopy`; every figure script accepts `--skip-maps`.

### Access to WeatherNext 3

* **Zarr archive (64 members).** The bucket is *Requester Pays*: a Google Cloud
  project with billing enabled is required (`--billing-project`). Running in
  `us-east1` avoids egress charges.
* **Earth Engine (percentiles).** An Earth Engine-enabled Google Cloud project
  (`--project`).

Credentials are taken, in this order, from `--credentials`, the environment
variable `EE_CREDENTIALS_PATH`, `~/.config/earthengine/credentials`
(`earthengine authenticate`), or Application Default Credentials
(`gcloud auth application-default login`). Service-account keys are accepted.

## Temporal matching

The SMN daily value is read from the gauge at 08:00 local time. For each
station and base date *d*:

1. The observation window is built in local time and converted to UTC. With
   the default `--smn-date-convention ending`, the value dated *d* is the
   24 h total **ending** at 08:00 on *d* (CLICOM convention), i.e. the window
   `[d−1 08:00, d 08:00)`; `starting` uses `[d 08:00, d+1 08:00)`.
2. The window start is assigned to the nearest 12 UTC initialization. For
   Mexican time zones the forecast window starts 1 h (UTC−5), 2 h (UTC−6),
   3 h (UTC−7) or 4 h (UTC−8) before the observation window; the offset is
   stored in every case (`forecast_start_minus_observation_start_h`).
3. For H > 24 h the observed total is the sum of H/24 consecutive daily values
   beginning on *d*. A case is dropped if any of these values is missing
   (`NULO` is never replaced by zero) or if the local window crosses a
   clock change.
4. The WN3 archive used here starts on 1 January 2026, so earlier
   initializations are skipped.

The same rule is applied to the three products, so their cases share keys,
initializations and windows. Options: `--cycle`, `--smn-observation-hour`,
`--smn-date-convention`, `--first-init-utc`, `--last-init-utc` and
`--max-abs-start-offset-h`. The settings used are written to
`requests_summary.json` next to the downloaded cases.

Spatial matching uses the nearest grid cell, without interpolation: the WN3
0.1° cell and the GFS 0.25° grid point. Station-to-cell distances are stored.

## Stage 1: downloads (`download/`)

| Script | Output |
|---|---|
| `download_smn.py` | `data/smn/<state>/diaNNNNN.txt` for every station of the KMZ catalogue |
| `download_wn3_ensemble.py` | `data/wn3_ensemble/cases/` – 64 accumulated members per case |
| `download_wn3_percentiles.py` | `data/wn3_percentiles/cases/` – summed hourly mean and p10…p90 |
| `download_gfs.py download/verify/extract` | `data/gfs/grib/` (≈0.5 MB per field via HTTP Range) and `data/gfs/cases/` |
| `download_wn3_cell_field.py` | `data/wn3_cell_field/*.npz` – gridded field for the cell-by-cell figure |

Typical run (each command is resumable; rerun it after an interruption):

```bash
python download/download_smn.py
python download/download_wn3_ensemble.py --billing-project MY_PROJECT --only-init-utc 2026-01-02T12:00:00Z  # smoke test
python download/download_wn3_ensemble.py --billing-project MY_PROJECT
python download/download_wn3_percentiles.py --project MY_EE_PROJECT
python download/download_gfs.py all --start-date 2026-01-01 --end-date 2026-12-31
python download/download_wn3_cell_field.py --project MY_EE_PROJECT --init-utc 2026-09-22T12:00:00Z
```

or, for everything, `WN3_BILLING_PROJECT=... EE_PROJECT=... bash scripts/run_downloads.sh`.

Notes:

* Download the SMN files first: the forecast downloaders build their requests
  from the stations and dates with valid observations, so rerun them after
  the SMN files are updated. The GFS extractor rebuilds partitions whose SMN
  requests have changed; for WN3 use `--overwrite` or a new `--data-output`.
* Future GFS cycles are recorded as `pending`, not as failures.
* The Zarr downloader checks that the ensemble has exactly 64 members and that
  each case has H valid hourly values; an incomplete partition stops the run.
* The Earth Engine downloader samples the native 0.1° grid of the collection.
  Partitions with fewer cases than requested are listed in
  `incomplete_partitions.json`.

## Stage 2: comparisons (`comparisons/`)

Run in this order (or `bash scripts/run_comparisons.sh`):

| Step | Script | Main products |
|---|---|---|
| 1 | `score_wn3_ensemble.py` | fair/empirical CRPS, WIS, bias, MAE, RMSE, coverage, spread–skill, Brier, reliability, rank histograms (`results/wn3_ensemble/`) |
| 2 | `score_wn3_percentiles.py` | WIS, coverage, width and errors of the percentile sum (`results/wn3_percentiles/`) |
| 3 | `score_gfs.py` | GFS bias, MAE, RMSE and contingency scores (`results/gfs/`) |
| 4 | `bootstrap_wn3_ensemble.py` | initialization-block bootstrap intervals of the ensemble scores |
| 5 | `compare_ensemble_vs_percentiles.py` | paired member-wise vs percentile-sum comparison |
| 6 | `compare_gfs_wn3.py` | three-product paired sample; GFS vs WN3 point summaries, MAE/RMSE skill, CSI/ETS, bootstrap |
| 7 | `supplementary_analysis.py` | trace-amount (gauge-resolution) sensitivity, wet/dry miss direction, CRPSS and BSS vs GFS, intensity, season and training-period stratification, station wins |
| 8 | `figures_wn3_ensemble.py`, `figures_wn3_percentiles.py`, `figures_observations.py`, `figure_cell_by_cell.py` | remaining figures and tables |

Figures (PNG and PDF) go to `paper/figures/` and LaTeX fragments to
`paper/generated/`, with the names used by the manuscript (for example
`raw_vs_percentile_2026.png`, `table_gfs_vs_wn3.tex`,
`report_values_gfs.tex`). Copy both folders next to the manuscript.

Every scoring script refuses an incomplete download (missing initializations
listed in `requests_summary.json`, or entries in `download_failures.json`)
unless `--allow-incomplete` is given. Every output directory contains a
`manifest.json` with definitions, sample sizes and SHA-256 checksums.

### Definitions

* **Samples.** Each product is first scored on its own station–dates present at
  the four horizons. Comparisons use the intersection of the products, matched
  one-to-one by station, date and horizon, with identical observation and
  initialization, again keeping only station–dates with all four horizons.
* **Aggregation.** Micro (equal-case) averages pool all cases; macro
  (equal-station) averages first average within each station with at least
  10 cases. RMSE is formed from squared errors.
* **Ensemble.** Quantiles use linear interpolation between ordered members of
  the accumulated totals. Fair CRPS follows Ferro (2014). WIS uses the median
  and the central 50% and 80% intervals: `WIS = [0.5|y−p50| + 0.25 IS0.5 + 0.10 IS0.2] / 2.5`.
  Ranks are randomized among ties (65 bins).
* **Events.** Thresholds 0.1, 1, 5, 10, 25 and 50 mm refer to the total over
  the complete horizon. The fair Brier score subtracts `p(1−p)/(M−1)`.
* **Comparison with GFS.** The CRPS of a point forecast is its absolute error
  and the Brier score of a deterministic forecast uses its 0/1 event forecast,
  so CRPSS = 1 − CRPS(WN3)/MAE(GFS) and BSS compare WN3 with GFS on the same
  cases. Skill scores are ratios of summed losses.
* **Trace amounts.** The sensitivity analysis sets amounts below 0.1 mm to zero
  in the observation and in every forecast quantile, `g(x) = x·1(x ≥ 0.1)`.
* **Uncertainty.** Block bootstrap over initializations (all stations and
  horizons of a run stay together), 2,000 replicates, 95% percentile intervals.
* **Percentile monotonicity.** The order p10 ≤ … ≤ p90 is checked for the
  percentile sums. Values are never modified; by default every horizon of a
  station–date with an inversion larger than 1e−8 mm is removed from the
  paired comparison and listed in `percentile_monotonicity_exclusions.csv`
  (`--nonmonotone-percentile-policy error` stops instead).
* **Strata.** Dry season January–May, rainy season June–October; WN3 training
  cutoff 1 July 2026 (initialization time).

## Tests

```bash
pip install pytest
python -m pytest
```

The tests check the temporal matching (time zones, conventions, clock changes),
the scores against their definitions, the GFS index and grid helpers, and run
the complete comparison stage on a small synthetic data set.

## Data sources and terms

* SMN daily climatological data: https://smn.conagua.gob.mx/ (station catalogue
  `EstacionesClimatologicas.kmz`, included in `data/`).
* GFS: NOAA Open Data Dissemination, https://registry.opendata.aws/noaa-gfs-bdp-pds/
* WeatherNext 3: Google Cloud Storage archive and Earth Engine collection
  `projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg`. The
  data are experimental and subject to the WeatherNext terms of use.
* The cell-by-cell figure needs a municipal boundary shapefile (for example the
  OCHA/HDX `mex_admin2` boundaries) placed in `data/municipalities/`.
