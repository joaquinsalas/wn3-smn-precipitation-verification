"""Constants shared by the download and comparison workflows."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Study design
# ---------------------------------------------------------------------------

#: Calendar year of the base observation dates.
DEFAULT_YEAR = 2026

#: Accumulation horizons (hours). Each horizon H is compared with the sum of
#: H/24 consecutive SMN daily totals.
HORIZONS = (24, 48, 72, 96)

#: Synoptic initialization used for every forecast product (UTC hour). 12 UTC
#: is the synoptic cycle closest to the 08:00 local reading of SMN gauges.
DEFAULT_CYCLE_HOUR_UTC = 12

#: Local clock hour at which SMN climatological gauges are read.
DEFAULT_SMN_OBSERVATION_HOUR = 8

#: Meaning of the SMN date label.
#: ``ending``  : the value dated d is the 24 h total ending at 08:00 local on d
#:               (CLICOM convention: window [d-1 08:00, d 08:00)).
#: ``starting``: the value dated d is the 24 h total starting at 08:00 local on
#:               d (window [d 08:00, d+1 08:00)).
SMN_DATE_CONVENTIONS = ("ending", "starting")
DEFAULT_SMN_DATE_CONVENTION = "ending"

#: Event thresholds (mm), always totals over the complete horizon.
THRESHOLDS_MM = (0.1, 1.0, 5.0, 10.0, 25.0, 50.0)

#: Minimum number of cases for a station to enter station-level (macro) results.
MINIMUM_STATION_CASES = 10

#: Initialization-block bootstrap defaults.
BOOTSTRAP_REPLICATES = 2000
CONFIDENCE_LEVEL = 0.95

#: Gauge reporting resolution used for the trace-amount sensitivity analysis.
CENSORING_THRESHOLD_MM = 0.1

#: Observed-intensity classes (mm over the horizon), left-closed.
INTENSITY_EDGES = (0.0, 0.1, 10.0, 25.0, 50.0, np.inf)
INTENSITY_LABELS = ("<0.1", "0.1-10", "10-25", "25-50", ">=50")

#: Rainy season months (June-October); the rest of the sample is "dry".
RAINY_SEASON_MONTHS = (6, 7, 8, 9, 10)

#: The operational WN3 model was trained with data up to 1 July 2026.
WN3_TRAINING_CUTOFF_UTC = "2026-07-01T00:00:00Z"

# ---------------------------------------------------------------------------
# Case tables
# ---------------------------------------------------------------------------

CASE_KEY_COLUMNS = ("station_id", "observation_date", "nominal_horizon_h")

#: Explicit observation and forecast windows kept in every case.
AUDIT_COLUMNS = (
    "init_utc",
    "observation_window_start_utc",
    "observation_window_end_utc",
    "forecast_window_start_utc",
    "forecast_window_end_utc",
    "observation_window_start_lead_h",
    "observation_window_end_lead_h",
    "forecast_window_start_lead_h",
    "forecast_window_end_lead_h",
    "forecast_start_minus_observation_start_h",
    "forecast_end_minus_observation_end_h",
)
DATETIME_AUDIT_COLUMNS = (
    "init_utc",
    "observation_window_start_utc",
    "observation_window_end_utc",
    "forecast_window_start_utc",
    "forecast_window_end_utc",
)

# ---------------------------------------------------------------------------
# WeatherNext 3
# ---------------------------------------------------------------------------

ENSEMBLE_MEMBERS = 64
MEMBER_COLUMNS = tuple(f"member_{member:02d}_mm" for member in range(ENSEMBLE_MEMBERS))

QUANTILE_LEVELS = (0.10, 0.25, 0.50, 0.75, 0.90)
QUANTILE_NAMES = ("p10", "p25", "p50", "p75", "p90")

#: Public Zarr archive of the complete 64-member ensemble (Requester Pays).
WN3_BUCKET = "weathernext3_spatial"
WN3_ZARR_PREFIX = "weathernext_3_0_0/zarr/2026_to_present"
WN3_VARIABLE = "total_precipitation_1hr"
#: First initialization stored in the 2026_to_present archive.
WN3_FIRST_INITIALIZATION_UTC = "2026-01-01T00:00:00Z"

#: Earth Engine collection with hourly ensemble mean and percentiles.
WN3_EE_COLLECTION = "projects/gcp-public-data-weathernext/assets/weathernext_3_0_0_0p1deg"
WN3_EE_BANDS = {
    "mean_mm": "total_precipitation_1hr_mean",
    "p10_mm": "total_precipitation_1hr_p10",
    "p25_mm": "total_precipitation_1hr_p25",
    "p50_mm": "total_precipitation_1hr_p50",
    "p75_mm": "total_precipitation_1hr_p75",
    "p90_mm": "total_precipitation_1hr_p90",
}
#: Nominal scale (m) of the 0.1 degree WN3 grid used when sampling points.
WN3_EE_SCALE_M = 11132

# ---------------------------------------------------------------------------
# GFS
# ---------------------------------------------------------------------------

GFS_MODEL = "NOAA GFS operational v16"
GFS_BASE_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GFS_FALLBACK_URL = "https://storage.googleapis.com/global-forecast-system"
GFS_RESOLUTION = "0p25"
GFS_UNITS_MM = ("kgm**-2", "kgm-2", "kgm^-2", "mm")

# ---------------------------------------------------------------------------
# Maps
# ---------------------------------------------------------------------------

MEXICO_EXTENT = (-118.5, -86.0, 14.0, 33.5)
