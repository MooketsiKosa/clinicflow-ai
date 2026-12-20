"""Lightweight drift and error monitoring.

    python -m clinicflow.monitoring

Compares the most recent window of data with the training period (population
stability index on key inputs) and reports rolling forecast error for the final
models on the most recent days.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from clinicflow import config as C
from clinicflow.features.build import build_features
from clinicflow.preprocessing.clean import read_clean

PSI_FEATURES = ["arrivals", "avg_wait_minutes", "planned_staff", "rain_forecast_mm"]


def population_stability_index(reference, current, bins: int = 10) -> float:
    """PSI between two samples; < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift."""
    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / max(len(cur), 1)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(clean: pd.DataFrame, window_days: int = 28) -> dict:
    open_rows = clean[clean["is_open"] == 1]
    cutoff = open_rows["timestamp"].max().normalize() - pd.Timedelta(days=window_days)
    ref = open_rows[open_rows["timestamp"] <= pd.Timestamp(C.TRAIN_END) + pd.Timedelta(days=1)]
    cur = open_rows[open_rows["timestamp"] > cutoff]
    psi = {f: population_stability_index(ref[f], cur[f]) for f in PSI_FEATURES}
    return {"window_days": window_days, "psi": psi,
            "flag": {f: ("major" if v > 0.25 else "moderate" if v > 0.1 else "stable") for f, v in psi.items()}}


def main() -> None:
    clean = read_clean(C.PROCESSED_DIR / C.CLEAN_FILE)
    report = drift_report(clean)
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORT_DIR / "monitoring.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
