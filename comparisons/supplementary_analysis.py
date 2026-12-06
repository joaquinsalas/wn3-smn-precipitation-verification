#!/usr/bin/env python3
"""Supplementary paired diagnostics on the common three-product sample.

Reads only case tables written earlier in the pipeline and keeps exactly the
paired sample (GFS, WN3 member-wise totals and WN3 percentile sum present at
24, 48, 72 and 96 h). It adds:

1. a gauge-resolution sensitivity of coverage and WIS in which amounts below
   c (default 0.1 mm) are set to zero in the observation and in every
   forecast quantile, g_c(x) = x 1(x >= c);
2. coverage and the direction of interval misses on dry (< c) and wet
   (>= c) observations;
3. a proper probabilistic comparison with GFS: the CRPS of a point forecast
   is its absolute error and the Brier score of a deterministic forecast uses
   its 0/1 event forecast, so WN3 CRPS and Brier scores are compared with GFS
   on the same cases (CRPSS and BSS);
4. stratification by observed intensity, season (Jan-May / Jun-Oct) and
   initialization before/after the WN3 training cutoff (1 July 2026), and the
   fraction of stations at which WN3 beats GFS.

Uncertainty: initialization-block bootstrap (all stations and horizons of an
initialization are resampled together); skill scores are recomputed from
summed losses in every replicate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run without installation

from wn3smn.bootstrap import block_sums, block_weights, percentile_interval  # noqa: E402
from wn3smn.cli import PAPER_ROOT, RESULTS_ROOT, nonnegative_float, positive_int, probability, run_main  # noqa: E402
from wn3smn.constants import (  # noqa: E402
    BOOTSTRAP_REPLICATES, CASE_KEY_COLUMNS, CENSORING_THRESHOLD_MM, CONFIDENCE_LEVEL, DEFAULT_YEAR,
    HORIZONS, INTENSITY_EDGES, INTENSITY_LABELS, MINIMUM_STATION_CASES, QUANTILE_NAMES,
    RAINY_SEASON_MONTHS, THRESHOLDS_MM, WN3_TRAINING_CUTOFF_UTC,
)
from wn3smn.io import atomic_json, atomic_to_csv, canonical_utc, output_record, utc_now  # noqa: E402
from wn3smn.latex import integer, number, tabular, with_interval  # noqa: E402
from wn3smn.plotting import MUTED, SERIES, plt, save_figure, style_axis  # noqa: E402
from wn3smn.scores import censor, probability_column, threshold_token, weighted_interval_score  # noqa: E402

GENERATOR = "comparisons/supplementary_analysis.py"
KEYS = list(CASE_KEY_COLUMNS)
POINT_PRODUCTS = {"gfs": "gfs_mm", "raw_mean": "raw_mean_mm", "raw_median": "raw_p50_mm",
                  "ps_mean": "percentile_sum_mean_mm", "ps_median": "percentile_sum_p50_mm"}
INTERVAL_PRODUCTS = ("raw", "percentile_sum")
PRODUCT_LABELS = {"raw": "WN3 members", "percentile_sum": "WN3 percentile sum"}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gfs-wn3-cases", type=Path, default=RESULTS_ROOT / "gfs_vs_wn3" / "cases.csv.gz")
    parser.add_argument("--pair-cases", type=Path, default=RESULTS_ROOT / "ensemble_vs_percentiles" / "cases.csv.gz")
    parser.add_argument("--ensemble-diagnostics", type=Path,
                        default=RESULTS_ROOT / "wn3_ensemble" / "case_diagnostics.csv.gz")
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT / "supplementary")
    parser.add_argument("--figure-output", type=Path, default=PAPER_ROOT / "figures")
    parser.add_argument("--latex-output", type=Path, default=PAPER_ROOT / "generated")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="Suffix of the figure names.")
    parser.add_argument("--censoring-threshold-mm", type=nonnegative_float, default=CENSORING_THRESHOLD_MM)
    parser.add_argument("--minimum-station-cases", type=positive_int, default=MINIMUM_STATION_CASES)
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--confidence-level", type=probability, default=CONFIDENCE_LEVEL)
    parser.add_argument("--training-cutoff-utc", default=WN3_TRAINING_CUTOFF_UTC)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--dpi", type=positive_int, default=300)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def read(path: Path, columns: list[str]):
    import pandas as pd

    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run the earlier comparison steps first")
    frame = pd.read_csv(path, usecols=columns, dtype={"station_id": str})
    frame["station_id"] = frame["station_id"].str.zfill(5)
    frame["init_utc"] = canonical_utc(frame["init_utc"])
    return frame


def load_cases(args):
    import pandas as pd

    gfs = read(args.gfs_wn3_cases, KEYS + ["init_utc", "observation_mm", "station_latitude", "station_longitude",
                                           *POINT_PRODUCTS.values()])
    quantiles = [f"{product}_{name}_mm" for product in INTERVAL_PRODUCTS for name in QUANTILE_NAMES]
    pairs = read(args.pair_cases, KEYS + ["init_utc", "observation_mm"]
                 + [column for column in quantiles if column not in ("raw_p50_mm", "percentile_sum_p50_mm")])
    probabilities = [probability_column(threshold) for threshold in THRESHOLDS_MM]
    diagnostics = read(args.ensemble_diagnostics, KEYS + ["init_utc", "observation_mm", "crps_mm", "fair_crps_mm",
                                                         "ensemble_spread_mm", *probabilities])
    frame = gfs
    for other, suffix in ((pairs, "_pairs"), (diagnostics, "_diag")):
        frame = frame.merge(other, on=KEYS, how="inner", suffixes=("", suffix), validate="one_to_one")
        if not np.allclose(frame["observation_mm"], frame[f"observation_mm{suffix}"], rtol=0, atol=1e-6):
            raise ValueError(f"Observation disagreement with the {suffix} table")
        if not (frame["init_utc"] == frame[f"init_utc{suffix}"]).all():
            raise ValueError(f"Initialization disagreement with the {suffix} table")
        frame = frame.drop(columns=[f"observation_mm{suffix}", f"init_utc{suffix}"])
    if len(frame) != len(gfs):
        raise ValueError("The ensemble tables do not cover every paired GFS/WN3 case")
    if not (frame.groupby(["station_id", "observation_date"]).size() == len(HORIZONS)).all():
        raise ValueError("The paired sample is not complete across the four horizons")
    month = pd.to_datetime(frame["observation_date"]).dt.month
    frame["season"] = np.where(month.isin(RAINY_SEASON_MONTHS), "rainy", "dry")
    cutoff = pd.Timestamp(args.training_cutoff_utc.replace("Z", "+00:00"))
    frame["training_period"] = np.where(pd.to_datetime(frame["init_utc"], utc=True) < cutoff, "before", "after")
    return frame


# ---------------------------------------------------------------------------
# Derived case columns
# ---------------------------------------------------------------------------

def add_columns(frame, threshold: float):
    y = frame["observation_mm"].to_numpy(float)
    y_censored = censor(y, threshold)
    for product in INTERVAL_PRODUCTS:
        q = {name: frame[f"{product}_{name}_mm"].to_numpy(float) for name in QUANTILE_NAMES}
        q_censored = {name: censor(values, threshold) for name, values in q.items()}
        for label, obs, quant in (("orig", y, q), ("cens", y_censored, q_censored)):
            frame[f"{product}_{label}_cov50"] = ((obs >= quant["p25"]) & (obs <= quant["p75"])).astype(float)
            frame[f"{product}_{label}_cov80"] = ((obs >= quant["p10"]) & (obs <= quant["p90"])).astype(float)
            frame[f"{product}_{label}_below80"] = (obs < quant["p10"]).astype(float)
            frame[f"{product}_{label}_above80"] = (obs > quant["p90"]).astype(float)
            frame[f"{product}_{label}_width80"] = quant["p90"] - quant["p10"]
            frame[f"{product}_{label}_wis"] = weighted_interval_score(obs, *(quant[n] for n in QUANTILE_NAMES))
    frame["wet"] = y >= threshold
    for name, column in POINT_PRODUCTS.items():
        error = frame[column].to_numpy(float) - y
        frame[f"{name}_err"], frame[f"{name}_ae"], frame[f"{name}_se"] = error, np.abs(error), error**2
    for tau in THRESHOLDS_MM:
        token = threshold_token(tau)
        event = (y >= tau).astype(float)
        frame[f"event_{token}"] = event
        frame[f"gfs_bs_{token}"] = ((frame["gfs_mm"].to_numpy(float) >= tau).astype(float) - event) ** 2
        frame[f"wn3_bs_{token}"] = (frame[probability_column(tau)].to_numpy(float) - event) ** 2
    return frame


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def ratio(numerator, denominator):
    """Elementwise ratio; NaN where the reference loss is zero (no events)."""
    numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator != 0, numerator / denominator, np.nan)


def resample(subset, columns: list[str], replicates: int, seed: int):
    sums, counts = block_sums(subset, columns)
    weights = block_weights(len(counts), replicates, seed)
    return sums.sum(axis=0), counts.sum(), weights @ sums, weights @ counts, len(counts)


def interval_table(frame, args):
    import pandas as pd

    records = []
    censoring = f"<{args.censoring_threshold_mm:g} mm set to 0"
    specs = [(p, label, m) for p in INTERVAL_PRODUCTS for label in ("orig", "cens")
             for m in ("cov50", "cov80", "below80", "above80", "width80", "wis")]
    columns = [f"{p}_{label}_{m}" for p, label, m in specs]
    for horizon in HORIZONS:
        subset = frame[frame["nominal_horizon_h"] == horizon]
        point, n, boot, boot_n, _ = resample(subset, columns, args.bootstrap_replicates, args.seed + horizon)
        for index, (product, label, metric) in enumerate(specs):
            lower, upper = percentile_interval(boot[:, index] / boot_n, args.confidence_level)
            records.append({"nominal_horizon_h": horizon, "product": product,
                            "censoring": "none" if label == "orig" else censoring, "metric": metric,
                            "estimate": point[index] / n, "ci_lower": lower, "ci_upper": upper, "n_cases": int(n)})
        for label in ("orig", "cens"):
            i, j = columns.index(f"raw_{label}_wis"), columns.index(f"percentile_sum_{label}_wis")
            lower, upper = percentile_interval((boot[:, i] - boot[:, j]) / boot_n, args.confidence_level)
            records.append({"nominal_horizon_h": horizon, "product": "raw_minus_percentile_sum",
                            "censoring": "none" if label == "orig" else censoring, "metric": "wis_difference",
                            "estimate": (point[i] - point[j]) / n, "ci_lower": lower, "ci_upper": upper,
                            "n_cases": int(n)})
    return pd.DataFrame(records)


def conditional_table(frame):
    import pandas as pd

    records = []
    for (horizon, wet), subset in frame.groupby(["nominal_horizon_h", "wet"]):
        total = int((frame["nominal_horizon_h"] == horizon).sum())
        for product in INTERVAL_PRODUCTS:
            for label in ("orig", "cens"):
                records.append({"nominal_horizon_h": int(horizon), "observation_class": "wet" if wet else "dry",
                                "product": product, "censoring": label, "n_cases": len(subset),
                                "fraction_of_cases": len(subset) / total,
                                **{metric: float(subset[f"{product}_{label}_{metric}"].mean())
                                   for metric in ("cov50", "cov80", "below80", "above80")},
                                "width80_mm": float(subset[f"{product}_{label}_width80"].mean()),
                                "wis_mm": float(subset[f"{product}_{label}_wis"].mean())})
    return pd.DataFrame(records)


def probabilistic_table(frame, args):
    import pandas as pd

    tokens = [threshold_token(t) for t in THRESHOLDS_MM]
    columns = (["gfs_ae", "crps_mm", "fair_crps_mm"] + [f"gfs_bs_{t}" for t in tokens]
               + [f"wn3_bs_{t}" for t in tokens] + [f"event_{t}" for t in tokens])
    records = []
    for horizon in HORIZONS:
        subset = frame[frame["nominal_horizon_h"] == horizon]
        point, n, boot, _, _ = resample(subset, columns, args.bootstrap_replicates, args.seed + 1000 + horizon)

        def skill_of(numerator: str, reference: str):
            i, j = columns.index(numerator), columns.index(reference)
            lower, upper = percentile_interval(1.0 - ratio(boot[:, i], boot[:, j]), args.confidence_level)
            return float(1.0 - ratio(point[i], point[j])), lower, upper

        for column, label in (("crps_mm", "CRPS"), ("fair_crps_mm", "fair CRPS")):
            estimate, lower, upper = skill_of(column, "gfs_ae")
            records.append({"nominal_horizon_h": horizon, "score": label, "threshold_mm": np.nan,
                            "wn3": point[columns.index(column)] / n, "gfs": point[columns.index("gfs_ae")] / n,
                            "observed_frequency": np.nan, "skill_vs_gfs": estimate,
                            "ci_lower": lower, "ci_upper": upper, "n_cases": int(n)})
        for tau, token in zip(THRESHOLDS_MM, tokens):
            estimate, lower, upper = skill_of(f"wn3_bs_{token}", f"gfs_bs_{token}")
            records.append({"nominal_horizon_h": horizon, "score": "Brier", "threshold_mm": tau,
                            "wn3": point[columns.index(f"wn3_bs_{token}")] / n,
                            "gfs": point[columns.index(f"gfs_bs_{token}")] / n,
                            "observed_frequency": point[columns.index(f"event_{token}")] / n,
                            "skill_vs_gfs": estimate, "ci_lower": lower, "ci_upper": upper, "n_cases": int(n)})
    return pd.DataFrame(records)


def intensity_table(frame):
    import pandas as pd

    work = frame.assign(intensity_class=pd.cut(frame["observation_mm"], list(INTENSITY_EDGES), right=False,
                                               labels=list(INTENSITY_LABELS)))
    records = []
    for (horizon, klass), subset in work.groupby(["nominal_horizon_h", "intensity_class"], observed=True):
        record = {"nominal_horizon_h": int(horizon), "observed_class_mm": str(klass), "n_cases": len(subset),
                  "mean_observation_mm": float(subset["observation_mm"].mean())}
        for product in ("gfs", "raw_mean", "raw_median", "ps_mean"):
            record[f"{product}_bias_mm"] = float(subset[f"{product}_err"].mean())
            record[f"{product}_mae_mm"] = float(subset[f"{product}_ae"].mean())
        record["raw_crps_mm"] = float(subset["crps_mm"].mean())
        records.append(record)
    return pd.DataFrame(records)


def stratified_skill_table(frame, args, column: str):
    import pandas as pd

    names = ["gfs_ae", "raw_mean_ae", "raw_median_ae", "gfs_se", "raw_mean_se", "crps_mm", "raw_cens_cov80",
             "percentile_sum_cens_cov80", "observation_mm", "gfs_bs_10", "wn3_bs_10", "gfs_bs_25", "wn3_bs_25"]
    records = []
    for offset, ((horizon, stratum), subset) in enumerate(frame.groupby(["nominal_horizon_h", column], sort=True)):
        point, n, boot, _, blocks = resample(subset, names, args.bootstrap_replicates, args.seed + 2000 + offset)
        get = lambda name: point[names.index(name)]  # noqa: E731
        bget = lambda name: boot[:, names.index(name)]  # noqa: E731

        def ratio_skill(numerator: str, reference: str):
            lower, upper = percentile_interval(1 - ratio(bget(numerator), bget(reference)), args.confidence_level)
            return float(1 - ratio(get(numerator), get(reference))), lower, upper

        mae = ratio_skill("raw_mean_ae", "gfs_ae")
        crpss = ratio_skill("crps_mm", "gfs_ae")
        bss10 = ratio_skill("wn3_bs_10", "gfs_bs_10")
        bss25 = ratio_skill("wn3_bs_25", "gfs_bs_25")
        records.append({
            "nominal_horizon_h": int(horizon), column: stratum, "n_cases": int(n), "n_initializations": blocks,
            "mean_observation_mm": get("observation_mm") / n,
            "gfs_mae_mm": get("gfs_ae") / n, "raw_mean_mae_mm": get("raw_mean_ae") / n,
            "raw_median_mae_mm": get("raw_median_ae") / n,
            "gfs_rmse_mm": np.sqrt(get("gfs_se") / n), "raw_mean_rmse_mm": np.sqrt(get("raw_mean_se") / n),
            "raw_crps_mm": get("crps_mm") / n,
            "raw_mean_mae_skill_vs_gfs": mae[0], "raw_mean_mae_skill_ci_lower": mae[1],
            "raw_mean_mae_skill_ci_upper": mae[2],
            "crps_skill_vs_gfs": crpss[0], "crps_skill_ci_lower": crpss[1], "crps_skill_ci_upper": crpss[2],
            "bss10_vs_gfs": bss10[0], "bss10_ci_lower": bss10[1], "bss10_ci_upper": bss10[2],
            "bss25_vs_gfs": bss25[0], "bss25_ci_lower": bss25[1], "bss25_ci_upper": bss25[2],
            "raw_cens_cov80": get("raw_cens_cov80") / n,
            "percentile_sum_cens_cov80": get("percentile_sum_cens_cov80") / n,
        })
    return pd.DataFrame(records)


def station_win_table(frame, minimum_cases: int):
    import pandas as pd

    records = []
    for horizon, subset in frame.groupby("nominal_horizon_h", sort=True):
        station = subset.groupby("station_id").agg(
            n=("gfs_ae", "size"), gfs_mae=("gfs_ae", "mean"), raw_mean_mae=("raw_mean_ae", "mean"),
            raw_median_mae=("raw_median_ae", "mean"), crps=("crps_mm", "mean"),
            gfs_mse=("gfs_se", "mean"), raw_mean_mse=("raw_mean_se", "mean"))
        station = station[station["n"] >= minimum_cases]
        records.append({
            "nominal_horizon_h": int(horizon), "n_stations": len(station),
            "fraction_raw_mean_mae_better": float((station["raw_mean_mae"] < station["gfs_mae"]).mean()),
            "fraction_raw_median_mae_better": float((station["raw_median_mae"] < station["gfs_mae"]).mean()),
            "fraction_raw_mean_rmse_better": float((station["raw_mean_mse"] < station["gfs_mse"]).mean()),
            "fraction_crps_better_than_gfs_mae": float((station["crps"] < station["gfs_mae"]).mean()),
            "median_station_mae_skill": float((1 - station["raw_mean_mae"] / station["gfs_mae"]).median()),
            "median_station_crps_skill": float((1 - station["crps"] / station["gfs_mae"]).median()),
        })
    return pd.DataFrame(records)


def sample_table(frame, threshold: float):
    import pandas as pd

    records = []
    for horizon, subset in frame.groupby("nominal_horizon_h", sort=True):
        records.append({"nominal_horizon_h": int(horizon), "n_cases": len(subset),
                        "fraction_dry_observations": float((subset["observation_mm"] < threshold).mean()),
                        "n_cases_dry_season": int((subset["season"] == "dry").sum()),
                        "n_cases_rainy_season": int((subset["season"] == "rainy").sum()),
                        "n_cases_before_training_cutoff": int((subset["training_period"] == "before").sum()),
                        "n_cases_after_training_cutoff": int((subset["training_period"] == "after").sum())})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# LaTeX and figures
# ---------------------------------------------------------------------------

def multirow(text, rows: int, first: bool) -> str:
    return rf"\multirow{{{rows}}}{{*}}{{{text}}}" if first else ""


def write_latex(tables, output: Path, threshold: float) -> list[Path]:
    paths = []
    t = tables["intervals"]
    body = []
    for position, horizon in enumerate(HORIZONS):
        for index, product in enumerate(INTERVAL_PRODUCTS):
            local = t[(t["nominal_horizon_h"] == horizon) & (t["product"] == product)]

            def pick(metric, censored):
                return local[(local["metric"] == metric) & ((local["censoring"] != "none") == censored)].iloc[0]

            body.append(f"{multirow(horizon, 2, index == 0)} & {PRODUCT_LABELS[product]} & "
                        f"{with_interval(*pick('cov80', False)[['estimate', 'ci_lower', 'ci_upper']])} & "
                        f"{with_interval(*pick('cov80', True)[['estimate', 'ci_lower', 'ci_upper']])} & "
                        f"{number(pick('wis', False)['estimate'])} & {number(pick('wis', True)['estimate'])} \\\\")
        if position < len(HORIZONS) - 1:
            body.append(r"\addlinespace")
    c = f"{threshold:g}"
    paths.append(tabular(output / "table_censored_coverage.tex", GENERATOR, "@{}rlrrrr@{}", [
        r"Lead & Product & Cov.\ 80\% & Cov.\ 80\% & WIS & WIS \\",
        rf"(h) & & strict & $<{c}$\,mm$\to0$ & strict (mm) & $<{c}$\,mm$\to0$ (mm) \\"], body))

    p = tables["probabilistic_vs_gfs"]
    body = []
    for horizon in HORIZONS:
        local = p[p["nominal_horizon_h"] == horizon]
        crps = local[local["score"] == "CRPS"].iloc[0]
        cells = [with_interval(crps.skill_vs_gfs, crps.ci_lower, crps.ci_upper)]
        for tau in (1.0, 10.0, 25.0):
            row = local[(local["score"] == "Brier") & np.isclose(local["threshold_mm"], tau)].iloc[0]
            cells.append(with_interval(row.skill_vs_gfs, row.ci_lower, row.ci_upper))
        body.append(f"{horizon} & {number(crps.gfs)} & {number(crps.wn3)} & " + " & ".join(cells) + r" \\")
    paths.append(tabular(output / "table_probabilistic_vs_gfs.tex", GENERATOR, "@{}rrrrrrr@{}", [
        r"Lead & GFS MAE & WN3 CRPS & CRPSS vs.\ GFS & BSS$_{1\,\mathrm{mm}}$ & BSS$_{10\,\mathrm{mm}}$ & "
        r"BSS$_{25\,\mathrm{mm}}$ \\",
        r"(h) & (mm) & (mm) & [95\% CI] & [95\% CI] & [95\% CI] & [95\% CI] \\"], body))

    it = tables["intensity"]
    body = []
    for horizon in (24, 96):
        local = it[it["nominal_horizon_h"] == horizon]
        for index, row in enumerate(local.itertuples(index=False)):
            klass = row.observed_class_mm.replace(">=", r"$\geq$").replace("<", r"$<$").replace("-", "--")
            body.append(f"{multirow(horizon, len(local), index == 0)} & {klass} & {integer(row.n_cases)} & "
                        f"{number(row.mean_observation_mm, 2)} & {number(row.gfs_bias_mm, 2)} & "
                        f"{number(row.raw_mean_bias_mm, 2)} & {number(row.gfs_mae_mm, 2)} & "
                        f"{number(row.raw_mean_mae_mm, 2)} \\\\")
        if horizon == 24:
            body.append(r"\addlinespace")
    paths.append(tabular(output / "table_intensity_stratified.tex", GENERATOR, "@{}rlrrrrrr@{}", [
        r"Lead & Observed & Cases & Mean obs. & \multicolumn{2}{c}{Bias (mm)} & \multicolumn{2}{c}{MAE (mm)} \\",
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"(h) & class (mm) & & (mm) & GFS & WN3 mean & GFS & WN3 mean \\"], body))

    s = tables["season"]
    body = []
    for position, horizon in enumerate(HORIZONS):
        local = s[s["nominal_horizon_h"] == horizon].sort_values("season")
        for index, row in enumerate(local.itertuples(index=False)):
            label = "Dry (Jan--May)" if row.season == "dry" else "Rainy (Jun--Oct)"
            body.append(f"{multirow(horizon, len(local), index == 0)} & {label} & {integer(row.n_cases)} & "
                        f"{number(row.gfs_mae_mm)} & {number(row.raw_mean_mae_mm)} & "
                        f"{with_interval(row.raw_mean_mae_skill_vs_gfs, row.raw_mean_mae_skill_ci_lower, row.raw_mean_mae_skill_ci_upper)} & "
                        f"{with_interval(row.crps_skill_vs_gfs, row.crps_skill_ci_lower, row.crps_skill_ci_upper)} \\\\")
        if position < len(HORIZONS) - 1:
            body.append(r"\addlinespace")
    paths.append(tabular(output / "table_seasonal_skill.tex", GENERATOR, "@{}rlrrrrr@{}", [
        r"Lead & Season & Cases & GFS MAE & WN3 mean MAE & MAE skill & CRPSS \\",
        r"(h) & & & (mm) & (mm) & [95\% CI] & [95\% CI] \\"], body))

    tp = tables["training_period"]
    body = []
    for position, horizon in enumerate(HORIZONS):
        local = tp[tp["nominal_horizon_h"] == horizon].sort_values("training_period", ascending=False)
        for index, row in enumerate(local.itertuples(index=False)):
            label = "Before cutoff (training window)" if row.training_period == "before" else "After cutoff"
            body.append(
                f"{multirow(horizon, len(local), index == 0)} & {label} & {integer(row.n_cases)} & "
                f"{with_interval(row.raw_mean_mae_skill_vs_gfs, row.raw_mean_mae_skill_ci_lower, row.raw_mean_mae_skill_ci_upper)} & "
                f"{with_interval(row.crps_skill_vs_gfs, row.crps_skill_ci_lower, row.crps_skill_ci_upper)} & "
                f"{with_interval(row.bss10_vs_gfs, row.bss10_ci_lower, row.bss10_ci_upper)} & "
                f"{with_interval(row.bss25_vs_gfs, row.bss25_ci_lower, row.bss25_ci_upper)} \\\\")
        if position < len(HORIZONS) - 1:
            body.append(r"\addlinespace")
    paths.append(tabular(output / "table_training_period_skill.tex", GENERATOR, "@{}rlrrrrr@{}", [
        r"Lead & Initializations & Cases & MAE skill & CRPSS & BSS$_{10\,\mathrm{mm}}$ & BSS$_{25\,\mathrm{mm}}$ \\",
        r"(h) & & & [95\% CI] & [95\% CI] & [95\% CI] & [95\% CI] \\"], body))
    return paths


def write_figures(tables, output: Path, year: int, dpi: int, threshold: float) -> list[Path]:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "lines.linewidth": 2})
    p = tables["probabilistic_vs_gfs"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    crps = p[p["score"] == "CRPS"].sort_values("nominal_horizon_h")
    ax = axes[0]
    ax.errorbar(crps["nominal_horizon_h"], crps["skill_vs_gfs"],
                yerr=[crps["skill_vs_gfs"] - crps["ci_lower"], crps["ci_upper"] - crps["skill_vs_gfs"]],
                color=SERIES[0], marker="o", markersize=7, markeredgecolor="white", capsize=3)
    for row in crps.itertuples(index=False):
        ax.annotate(f"{row.skill_vs_gfs:.2f}", (row.nominal_horizon_h, row.skill_vs_gfs),
                    textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax.set(xticks=HORIZONS, xlabel="Accumulation horizon (h)", ylabel="Skill relative to GFS",
           title="(a) CRPS skill score")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    style_axis(ax)
    ax = axes[1]
    brier = p[p["score"] == "Brier"]
    for color, (horizon, subset) in zip(SERIES, brier.groupby("nominal_horizon_h")):
        subset = subset.sort_values("threshold_mm")
        ax.fill_between(subset["threshold_mm"], subset["ci_lower"], subset["ci_upper"], color=color, alpha=0.12,
                        linewidth=0)
        ax.plot(subset["threshold_mm"], subset["skill_vs_gfs"], color=color, marker="o", markersize=6,
                markeredgecolor="white", label=f"{horizon} h")
    ax.set_xscale("log")
    ax.set_xticks(THRESHOLDS_MM)
    ax.set_xticklabels([f"{t:g}" for t in THRESHOLDS_MM])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set(xlabel="Accumulated-precipitation threshold (mm)", ylabel="Brier skill score relative to GFS",
           title="(b) Event probabilities vs. deterministic GFS")
    ax.legend(title="Horizon", frameon=False, ncol=2, loc="lower center")
    style_axis(ax)
    paths = save_figure(fig, output, f"wn3_probabilistic_skill_vs_gfs_{year}", dpi)

    t, c = tables["intervals"], tables["conditional"]
    labels = {"raw": "Accumulated members", "percentile_sum": "Percentile sum"}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    ax = axes[0]
    for color, product in zip(SERIES[:2], INTERVAL_PRODUCTS):
        for censored, style, suffix in ((False, (0, (4, 3)), "strict"), (True, "-", f"trace (<{threshold:g} mm) = 0")):
            sel = t[(t["product"] == product) & (t["metric"] == "cov80")
                    & ((t["censoring"] != "none") == censored)].sort_values("nominal_horizon_h")
            ax.plot(sel["nominal_horizon_h"], sel["estimate"], color=color, linestyle=style,
                    marker="o" if censored else "s", markersize=6, markeredgecolor="white",
                    label=f"{labels[product]}, {suffix}")
    ax.axhline(0.8, color=MUTED, linewidth=1, label="Nominal coverage 0.80")
    ax.set(xticks=HORIZONS, ylim=(0, 1), xlabel="Accumulation horizon (h)", ylabel="Central-80% interval coverage",
           title="(a) Coverage, strict vs. gauge resolution")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    style_axis(ax)
    ax = axes[1]
    wet = c[(c["observation_class"] == "wet") & (c["censoring"] == "cens")]
    width = 4.0
    offsets = {("raw", "below80"): -1.5, ("raw", "above80"): -0.5,
               ("percentile_sum", "below80"): 0.5, ("percentile_sum", "above80"): 1.5}
    for (product, metric), offset in offsets.items():
        sel = wet[wet["product"] == product].sort_values("nominal_horizon_h")
        color = SERIES[0] if product == "raw" else SERIES[1]
        ax.bar(sel["nominal_horizon_h"] + offset * width, sel[metric], width=width * 0.9,
               color=color if metric == "above80" else "white", edgecolor=color,
               hatch=None if metric == "above80" else "////", linewidth=1.2,
               label=f"{labels[product]}: obs. {'> p90' if metric == 'above80' else '< p10'}")
    ax.axhline(0.1, color=MUTED, linewidth=1, label="Nominal rate per tail 0.10")
    top = float(np.nanmax(wet[["below80", "above80"]].to_numpy(float))) if len(wet) else 0.0
    ax.set_ylim(0, max(0.45, 1.6 * top))
    ax.set(xlim=(8, 112), xticks=HORIZONS, xlabel="Accumulation horizon (h)",
           ylabel=f"Fraction of wet cases (obs. >= {threshold:g} mm)", title="(b) Direction of misses on wet days")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    style_axis(ax)
    return paths + save_figure(fig, output, f"wn3_coverage_sensitivity_{year}", dpi)


def main(argv=None) -> int:
    args = parse_args(argv)
    frame = add_columns(load_cases(args), args.censoring_threshold_mm)
    tables = {
        "sample": sample_table(frame, args.censoring_threshold_mm),
        "intervals": interval_table(frame, args),
        "conditional": conditional_table(frame),
        "probabilistic_vs_gfs": probabilistic_table(frame, args),
        "intensity": intensity_table(frame),
        "season": stratified_skill_table(frame, args, "season"),
        "training_period": stratified_skill_table(frame, args, "training_period"),
        "station_wins": station_win_table(frame, args.minimum_station_cases),
    }
    outputs = {name: atomic_to_csv(table, args.output_root / f"{name}.csv") for name, table in tables.items()}
    for path in write_latex(tables, args.latex_output, args.censoring_threshold_mm) + \
            write_figures(tables, args.figure_output, args.year, args.dpi, args.censoring_threshold_mm):
        outputs[path.name] = path
    atomic_json(args.output_root / "manifest.json", {
        "created_utc": utc_now(),
        "cases": len(frame), "station_dates": int(frame.groupby(["station_id", "observation_date"]).ngroups),
        "stations": int(frame["station_id"].nunique()), "initializations": int(frame["init_utc"].nunique()),
        "censoring_threshold_mm": args.censoring_threshold_mm,
        "censoring_rule": "amounts below the threshold set to zero in observations and forecast quantiles",
        "probabilistic_comparison": ("CRPS of a point forecast equals its absolute error; Brier score of a "
                                     "deterministic forecast uses its 0/1 event forecast"),
        "seasons": {"rainy": sorted(RAINY_SEASON_MONTHS), "dry": "other months"},
        "training_cutoff_utc": args.training_cutoff_utc,
        "bootstrap": {"unit": "init_utc", "replicates": args.bootstrap_replicates,
                      "confidence_level": args.confidence_level, "seed": args.seed},
        "outputs": {name: output_record(path) for name, path in outputs.items()},
    })
    print(tables["probabilistic_vs_gfs"].query("score == 'CRPS'").to_string(index=False), flush=True)
    print(tables["station_wins"].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_main(main))
