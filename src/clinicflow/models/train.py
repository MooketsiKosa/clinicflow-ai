"""Train, tune and persist the demand and waiting-time models.

Protocol (chronological, no shuffling):
  1. Fit candidates on the TRAIN period, choose hyper-parameters on VALIDATION.
  2. Keep the train-only models' validation predictions (used to tune alert cutoffs).
  3. Refit the chosen configuration on TRAIN+VALIDATION and score the untouched
     TEST period once.

Targets (open hours only): hourly ``arrivals`` and ``avg_wait_minutes``. Each gets
a point model (squared error) and 10%/90% quantile models for an uncertainty band.
Waiting time is constrained to be non-increasing in ``planned_staff``.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clinicflow import config as C
from clinicflow.evaluation.metrics import tune_cutoff
from clinicflow.features.build import CATEGORICAL, FEATURES

PARAM_GRID = [
    {"learning_rate": 0.05, "max_depth": 4, "max_iter": 300},
    {"learning_rate": 0.05, "max_depth": 6, "max_iter": 300},
    {"learning_rate": 0.10, "max_depth": 4, "max_iter": 200},
]
TARGETS = {"demand": "arrivals", "wait": "avg_wait_minutes"}
PRED_COLS = {
    "demand": ("pred_demand", "pred_demand_q10", "pred_demand_q90"),
    "wait": ("pred_wait", "pred_wait_q10", "pred_wait_q90"),
}


# ------------------------------------------------------------------ helpers
def prepare_model_frame(df_feat: pd.DataFrame) -> pd.DataFrame:
    """Open hours only, after the lag warm-up period."""
    warm = pd.Timestamp(C.DATA_START) + pd.Timedelta(days=C.WARMUP_DAYS)
    return df_feat[(df_feat["is_open"] == 1) & (df_feat["date"] >= warm)].reset_index(drop=True)


def split_frame(mf: pd.DataFrame):
    train = mf[mf["date"] <= pd.Timestamp(C.TRAIN_END)]
    val = mf[(mf["date"] > pd.Timestamp(C.TRAIN_END)) & (mf["date"] <= pd.Timestamp(C.VAL_END))]
    test = mf[mf["date"] > pd.Timestamp(C.VAL_END)]
    return train, val, test


def _monotone(target_name: str) -> dict | None:
    return {"planned_staff": -1} if target_name == "wait" else None


def make_hgb(params: dict, target_name: str, loss: str = "squared_error",
             quantile: float | None = None) -> HistGradientBoostingRegressor:
    kw = dict(loss=loss, categorical_features=CATEGORICAL, random_state=C.SEED,
              monotonic_cst=_monotone(target_name), **params)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


def make_ridge() -> Pipeline:
    cat = ["clinic_code", "hour", "dow", "month"]
    num = [f for f in FEATURES if f not in cat]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ])
    return Pipeline([("prep", prep), ("model", Ridge(alpha=1.0))])


def seasonal_naive(frame: pd.DataFrame, target_name: str, history: pd.DataFrame) -> np.ndarray:
    """Baseline: same clinic/hour one week earlier; fall back to the 3-week same-weekday
    mean, then the clinic/hour mean of the training history."""
    if target_name == "demand":
        first, second = frame["arrivals_lag_168"], frame["arrivals_mean_same_dow_3w"]
        col = "arrivals"
    else:
        first, second = frame["wait_lag_168"], frame["wait_mean_same_dow_3w"]
        col = "avg_wait_minutes"
    means = history.groupby(["clinic_id", "hour"])[col].mean()
    fallback = pd.Series(list(zip(frame["clinic_id"], frame["hour"]))).map(means).to_numpy()
    out = first.to_numpy(dtype=float)
    out = np.where(np.isnan(out), second.to_numpy(dtype=float), out)
    return np.where(np.isnan(out), fallback, out)


def _fit_xy(frame: pd.DataFrame, target: str):
    f = frame.dropna(subset=[target])
    return f[FEATURES], f[target].to_numpy(dtype=float)


def _predict_triplet(models: dict, frame: pd.DataFrame, clip_min: float = 0.0):
    X = frame[FEATURES]
    point = np.clip(models["point"].predict(X), clip_min, None)
    lo = np.minimum(np.clip(models["q10"].predict(X), clip_min, None), point)
    hi = np.maximum(np.clip(models["q90"].predict(X), clip_min, None), point)
    return point, lo, hi


def _fit_triplet(params: dict, name: str, X, y) -> dict:
    return {
        "point": make_hgb(params, name).fit(X, y),
        "q10": make_hgb(params, name, "quantile", 0.1).fit(X, y),
        "q90": make_hgb(params, name, "quantile", 0.9).fit(X, y),
    }


# ------------------------------------------------------------------ training
def train(df_feat: pd.DataFrame, artifact_dir: Path, raw_sha256: str | None = None,
          write: bool = True) -> dict:
    mf = prepare_model_frame(df_feat)
    train_df, val_df, test_df = split_frame(mf)
    trainval_df = pd.concat([train_df, val_df])
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("train/validation/test split has an empty partition")

    val_out = val_df[["timestamp", "date", "clinic_id", "hour", "dow", "is_day_after_holiday",
                      "planned_staff", "arrivals", "avg_wait_minutes"]].copy()
    test_out = test_df[val_out.columns].copy()
    final_models: dict[str, dict] = {}
    chosen: dict[str, dict] = {}
    tuning_log: dict[str, list] = {}

    for name, target in TARGETS.items():
        Xtr, ytr = _fit_xy(train_df, target)
        Xva, yva = _fit_xy(val_df, target)

        # 1) hyper-parameter selection on validation
        scores = []
        for params in PARAM_GRID:
            m = make_hgb(params, name).fit(Xtr, ytr)
            mae = float(np.mean(np.abs(np.clip(m.predict(Xva), 0, None) - yva)))
            scores.append({"params": params, "val_mae": mae})
        best = min(scores, key=lambda s: s["val_mae"])["params"]
        chosen[name], tuning_log[name] = best, scores

        # 2) train-only models -> validation predictions
        tr_models = _fit_triplet(best, name, Xtr, ytr)
        p, lo, hi = _predict_triplet(tr_models, val_df)
        c_pt, c_lo, c_hi = PRED_COLS[name]
        val_out[c_pt], val_out[c_lo], val_out[c_hi] = p, lo, hi
        val_out[f"base_{name}"] = seasonal_naive(val_df, name, train_df)
        ridge = make_ridge().fit(Xtr, ytr)
        val_out[f"ridge_{name}"] = np.clip(ridge.predict(val_df[FEATURES]), 0, None)

        # 3) refit on train+validation -> final models -> test predictions
        Xtv, ytv = _fit_xy(trainval_df, target)
        final_models[name] = _fit_triplet(best, name, Xtv, ytv)
        p, lo, hi = _predict_triplet(final_models[name], test_df)
        test_out[c_pt], test_out[c_lo], test_out[c_hi] = p, lo, hi
        test_out[f"base_{name}"] = seasonal_naive(test_df, name, trainval_df)
        ridge = make_ridge().fit(Xtv, ytv)
        test_out[f"ridge_{name}"] = np.clip(ridge.predict(test_df[FEATURES]), 0, None)

    vw = val_out.dropna(subset=["avg_wait_minutes"])
    alert_cutoff = tune_cutoff(vw["avg_wait_minutes"], vw["pred_wait"])

    meta = {
        "model_version": C.MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": "synthetic",
        "seed": C.SEED,
        "raw_data_sha256": raw_sha256,
        "periods": {
            "train": [str(train_df["date"].min().date()), C.TRAIN_END],
            "validation": [str((pd.Timestamp(C.TRAIN_END) + pd.Timedelta(days=1)).date()), C.VAL_END],
            "test": [str((pd.Timestamp(C.VAL_END) + pd.Timedelta(days=1)).date()), str(test_df["date"].max().date())],
            "rows": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        },
        "features": FEATURES,
        "hyperparameters": chosen,
        "tuning_log": tuning_log,
        "high_wait_minutes": C.HIGH_WAIT_MINUTES,
        "alert_cutoff_minutes": alert_cutoff,
        "wait_monotonic_constraint": {"planned_staff": "non-increasing"},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    bundle = {"models": final_models, "features": FEATURES, "meta": meta}
    if write:
        artifact_dir = Path(artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_dir / C.BUNDLE_FILE)
        (artifact_dir / C.METADATA_FILE).write_text(json.dumps(meta, indent=2))
    return {"bundle": bundle, "val": val_out, "test": test_out}
