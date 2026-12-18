import numpy as np
import pandas as pd

from clinicflow.features.build import FEATURES, build_features
from clinicflow.ingestion.synthetic import generate_hourly_visits
from clinicflow.preprocessing.clean import clean_frame


def _frame():
    return clean_frame(generate_hourly_visits("2024-01-01", "2024-03-31", seed=3))


def test_no_leakage_from_target_day_or_later():
    """Scrambling everything on/after day D must not change any feature on day D."""
    df = _frame()
    day = pd.Timestamp("2024-03-20")
    base = build_features(df)
    tampered = df.copy()
    mask = tampered["timestamp"] >= day
    rng = np.random.default_rng(0)
    tampered.loc[mask, "arrivals"] = rng.integers(0, 500, mask.sum())
    tampered.loc[mask, "avg_wait_minutes"] = rng.uniform(1, 400, mask.sum())
    other = build_features(tampered)
    a = base[base["date"] == day][FEATURES].reset_index(drop=True)
    b = other[other["date"] == day][FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_lag_alignment():
    feats = build_features(_frame())
    c1 = feats[feats["clinic_id"] == "CLN-01"].reset_index(drop=True)
    i = 1000
    assert c1.loc[i, "arrivals_lag_168"] == c1.loc[i - 168, "arrivals"]
    assert c1.loc[i, "arrivals_lag_24"] == c1.loc[i - 24, "arrivals"]


def test_last_open_day_skips_weekends():
    feats = build_features(_frame())
    c1 = feats[(feats["clinic_id"] == "CLN-01")]
    monday = c1[c1["date"] == pd.Timestamp("2024-03-04")]["last_open_day_total"].iloc[0]
    friday_total = c1[c1["date"] == pd.Timestamp("2024-03-01")]["arrivals"].sum()
    assert monday == friday_total


def test_features_have_no_all_nan_columns_after_warmup():
    feats = build_features(_frame())
    late = feats[(feats["date"] >= "2024-02-05") & (feats["is_open"] == 1)]
    assert not late[FEATURES].isna().all().any()
