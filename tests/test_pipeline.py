"""End-to-end run of the comparison workflow on synthetic case partitions."""

from __future__ import annotations

import importlib.util
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wn3smn.smn import load_station_observations, read_kmz_catalogue

ROOT = Path(__file__).resolve().parents[1]


def script(relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_smn_reader(synthetic):
    catalogue = read_kmz_catalogue(synthetic["kmz"])
    assert len(catalogue) == 5 and catalogue[0].daily_url.endswith(".txt")
    zones = {"09001": "America/Mexico_City", "07052": "America/Mexico_City", "23001": "America/Cancun",
             "26001": "America/Hermosillo", "02001": "America/Tijuana"}
    lookup = {(s.latitude, s.longitude): zones[s.station_id] for s in catalogue}
    stations, observations = load_station_observations(
        synthetic["smn_root"], synthetic["kmz"], 2026, timezone_lookup=lambda lat, lon: lookup[(lat, lon)])
    assert set(stations) == set(zones)
    assert all(value >= 0 for daily in observations.values() for value in daily.values())


def test_full_comparison_workflow(synthetic):
    data, results, paper = synthetic["products"], synthetic["results"], synthetic["paper"]
    figures, latex = paper / "figures", paper / "generated"
    common = ["--dpi", "72"]

    assert script("comparisons/score_wn3_ensemble.py").main(
        ["--data-root", str(data["wn3_ensemble"]), "--output-root", str(results / "ens"), "--minimum-cases", "5"]) == 0
    assert script("comparisons/score_wn3_percentiles.py").main(
        ["--data-root", str(data["wn3_percentiles"]), "--output-root", str(results / "pct"),
         "--minimum-cases", "5"]) == 0
    assert script("comparisons/score_gfs.py").main(
        ["--data-root", str(data["gfs"]), "--output-root", str(results / "gfs"), "--minimum-cases", "5"]) == 0
    assert script("comparisons/bootstrap_wn3_ensemble.py").main(
        ["--results-root", str(results / "ens"), "--latex-output", str(latex), "--replicates", "200"]) == 0
    assert script("comparisons/compare_ensemble_vs_percentiles.py").main(
        ["--ensemble-results", str(results / "ens"), "--percentile-data-root", str(data["wn3_percentiles"]),
         "--output-root", str(results / "evp"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--minimum-cases", "5", *common]) == 0
    assert script("comparisons/compare_gfs_wn3.py").main(
        ["--gfs-data-root", str(data["gfs"]), "--wn3-pair-cases", str(results / "evp" / "cases.csv.gz"),
         "--output-root", str(results / "gfs_vs_wn3"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--minimum-cases", "5", "--bootstrap-replicates", "200", *common]) == 0
    assert script("comparisons/supplementary_analysis.py").main(
        ["--gfs-wn3-cases", str(results / "gfs_vs_wn3" / "cases.csv.gz"),
         "--pair-cases", str(results / "evp" / "cases.csv.gz"),
         "--ensemble-diagnostics", str(results / "ens" / "case_diagnostics.csv.gz"),
         "--output-root", str(results / "supp"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--minimum-station-cases", "5", "--bootstrap-replicates", "200", *common]) == 0
    assert script("comparisons/figures_wn3_ensemble.py").main(
        ["--results-root", str(results / "ens"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--skip-maps", *common]) == 0
    assert script("comparisons/figures_wn3_percentiles.py").main(
        ["--results-root", str(results / "pct"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--skip-maps", *common]) == 0
    assert script("comparisons/figures_observations.py").main(
        ["--smn-root", str(synthetic["smn_root"]), "--kmz", str(synthetic["kmz"]),
         "--paired-stations", str(results / "gfs_vs_wn3" / "cases.csv.gz"), "--end-date", "2026-03-31",
         "--output-root", str(results / "obs"), "--figure-output", str(figures), "--latex-output", str(latex),
         "--skip-maps", "--availability-dpi", "72", *common]) == 0

    # Every product of the paired comparison uses the same station-date-horizon keys.
    gfs_cases = pd.read_csv(results / "gfs_vs_wn3" / "cases.csv.gz", dtype={"station_id": str})
    counts = gfs_cases.groupby("nominal_horizon_h").size()
    assert counts.nunique() == 1 and set(counts.index) == {24, 48, 72, 96}
    assert set(pd.to_datetime(gfs_cases["init_utc"]).dt.hour) == {12}

    supplementary = pd.read_csv(results / "supp" / "probabilistic_vs_gfs.csv")
    assert np.all(np.isfinite(supplementary.loc[supplementary["score"] == "CRPS", "skill_vs_gfs"]))

    manifest = json.loads((results / "ens" / "manifest.json").read_text())
    assert manifest["input"]["missing_partitions"] == 0
    expected = {
        "table_raw_global.tex", "table_raw_brier.tex", "report_values_raw.tex", "table_raw_bootstrap_ci.tex",
        "table_raw_bootstrap_ci_2col.tex", "table_raw_vs_percentile.tex", "report_values_raw_vs_percentile.tex",
        "table_gfs_vs_wn3.tex", "table_gfs_bootstrap_ci.tex", "table_gfs_global.tex", "report_values_gfs.tex",
        "table_censored_coverage.tex", "table_probabilistic_vs_gfs.tex", "table_intensity_stratified.tex",
        "table_seasonal_skill.tex", "table_training_period_skill.tex", "table_percentile_global.tex",
        "report_values_percentile.tex", "report_values_observations.tex",
    }
    assert expected <= {path.name for path in latex.iterdir()}
    for stem in ("raw_global_performance_by_horizon_2026", "raw_spread_skill_by_horizon_2026",
                 "raw_brier_by_threshold_2026", "raw_reliability_diagrams_2026", "raw_rank_histograms_2026",
                 "raw_vs_percentile_2026", "gfs_vs_wn3_by_horizon_2026", "gfs_threshold_performance_2026",
                 "wn3_probabilistic_skill_vs_gfs_2026", "wn3_coverage_sensitivity_2026",
                 "global_performance_by_horizon_2026", "monthly_observed_precipitation_2026",
                 "grafica_disponibilidad_estaciones_2026_fondo_blanco"):
        assert (figures / f"{stem}.png").is_file(), stem


def test_incomplete_download_is_refused(synthetic, tmp_path):
    import shutil

    source = synthetic["products"]["gfs"]
    copy = tmp_path / "gfs"
    shutil.copytree(source, copy)
    sorted((copy / "cases").glob("cases_*.csv.gz"))[0].unlink()
    module = script("comparisons/score_gfs.py")
    assert module.main.__module__  # loaded
    from wn3smn.cli import run_main

    assert run_main(module.main, ["--data-root", str(copy), "--output-root", str(tmp_path / "out")]) == 1
    assert run_main(module.main, ["--data-root", str(copy), "--output-root", str(tmp_path / "out"),
                                  "--allow-incomplete", "--minimum-cases", "5"]) == 0
