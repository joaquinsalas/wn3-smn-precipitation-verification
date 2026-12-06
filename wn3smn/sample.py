"""Sample construction: common four-horizon samples and paired intersections."""

from __future__ import annotations

import numpy as np

from .constants import AUDIT_COLUMNS, CASE_KEY_COLUMNS, DATETIME_AUDIT_COLUMNS, HORIZONS

STATION_DATE = ["station_id", "observation_date"]


def select_common_four_horizons(frame):
    """Keep station-dates present at all four horizons (equal counts per horizon)."""
    import pandas as pd

    counts = frame.groupby(STATION_DATE)["nominal_horizon_h"].nunique()
    complete = counts[counts == len(HORIZONS)].index
    if not len(complete):
        raise ValueError("No station-date is available at all four horizons")
    keys = pd.DataFrame(complete.tolist(), columns=STATION_DATE)
    result = (
        frame.merge(keys, on=STATION_DATE, how="inner")
        .sort_values(list(CASE_KEY_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )
    if len(result) != len(keys) * len(HORIZONS):
        raise ValueError("The common sample contains duplicated or missing horizons")
    return result


def strict_pair(left, right, left_columns=None, right_columns=None):
    """Inner join by case key, then keep station-dates with all four horizons.

    Returns ``(left_strict, right_strict, initial_matches, station_dates)``
    with both frames ordered identically.
    """
    import pandas as pd

    keys = list(CASE_KEY_COLUMNS)
    matched = left[keys].merge(right[keys], on=keys, how="inner")
    if matched.empty:
        raise ValueError("The products have no case keys in common")
    counts = matched.groupby(STATION_DATE)["nominal_horizon_h"].nunique()
    complete_index = counts[counts == len(HORIZONS)].index
    if not len(complete_index):
        raise ValueError("No paired station-date has all four horizons")
    complete = pd.DataFrame(complete_index.tolist(), columns=STATION_DATE)
    strict_keys = (
        matched.merge(complete, on=STATION_DATE, how="inner")
        .sort_values(keys, kind="stable")
        .reset_index(drop=True)
    )
    if len(strict_keys) != len(complete) * len(HORIZONS):
        raise AssertionError("Strict intersection does not contain four horizons per station-date")
    left_frame = left if left_columns is None else left[list(dict.fromkeys([*keys, *left_columns]))]
    right_frame = right if right_columns is None else right[list(dict.fromkeys([*keys, *right_columns]))]
    left_strict = strict_keys.merge(left_frame, on=keys, how="left", validate="one_to_one")
    right_strict = strict_keys.merge(right_frame, on=keys, how="left", validate="one_to_one")
    return left_strict, right_strict, len(matched), len(complete)


def verify_paired_observations(left, right, tolerance_mm: float, labels=("left", "right")) -> None:
    difference = np.abs(left["observation_mm"].to_numpy(float) - right["observation_mm"].to_numpy(float))
    if np.any(difference > tolerance_mm):
        index = int(np.argmax(difference))
        key = left.loc[index, list(CASE_KEY_COLUMNS)].to_dict()
        raise ValueError(
            f"Observation mismatch at {key}: {labels[0]}={left.loc[index, 'observation_mm']}, "
            f"{labels[1]}={right.loc[index, 'observation_mm']}"
        )


def verify_paired_audit(left, right, columns=AUDIT_COLUMNS) -> None:
    """Require identical initializations and observation/forecast windows."""
    import pandas as pd

    for column in columns:
        if column not in left or column not in right:
            raise ValueError(f"Audit column {column} is missing from one product")
        if column in DATETIME_AUDIT_COLUMNS:
            equal = (
                pd.to_datetime(left[column], utc=True).to_numpy()
                == pd.to_datetime(right[column], utc=True).to_numpy()
            )
        else:
            equal = np.isclose(left[column].to_numpy(float), right[column].to_numpy(float), rtol=0, atol=1e-9)
        if not np.all(equal):
            index = int(np.flatnonzero(~equal)[0])
            key = left.loc[index, list(CASE_KEY_COLUMNS)].to_dict()
            raise ValueError(f"Audit metadata mismatch in {column} at {key}")


def validate_audit_columns(frame, label: str) -> None:
    """Check that the audit windows are internally consistent with init and H."""
    import pandas as pd

    missing = [column for column in AUDIT_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"{label}: missing audit columns {missing}")
    if frame[list(AUDIT_COLUMNS)].isna().any(axis=None):
        raise ValueError(f"{label}: missing audit values")
    horizons = frame["nominal_horizon_h"].to_numpy(int).astype(float)
    init = pd.to_datetime(frame["init_utc"], utc=True)
    observation_start = pd.to_datetime(frame["observation_window_start_utc"], utc=True)
    observation_end = pd.to_datetime(frame["observation_window_end_utc"], utc=True)
    forecast_start = pd.to_datetime(frame["forecast_window_start_utc"], utc=True)
    forecast_end = pd.to_datetime(frame["forecast_window_end_utc"], utc=True)

    def hours(delta):
        return delta.dt.total_seconds().to_numpy() / 3600.0

    if not (forecast_start == init).all():
        raise ValueError(f"{label}: forecast windows must start at the initialization")
    if not np.allclose(hours(forecast_end - forecast_start), horizons):
        raise ValueError(f"{label}: forecast window length differs from the horizon")
    if not np.allclose(hours(observation_end - observation_start), horizons):
        raise ValueError(f"{label}: observation window length differs from the horizon")
    expected = {
        "observation_window_start_lead_h": hours(observation_start - init),
        "observation_window_end_lead_h": hours(observation_end - init),
        "forecast_window_start_lead_h": np.zeros(len(frame)),
        "forecast_window_end_lead_h": horizons,
        "forecast_start_minus_observation_start_h": hours(forecast_start - observation_start),
        "forecast_end_minus_observation_end_h": hours(forecast_end - observation_end),
    }
    for column, values in expected.items():
        if not np.allclose(frame[column].to_numpy(float), values, rtol=0, atol=1e-9):
            raise ValueError(f"{label}: inconsistent audit column {column}")
    if init.groupby([frame["station_id"], frame["observation_date"]]).nunique().max() != 1:
        raise ValueError(f"{label}: the horizons of a station-date use different initializations")
