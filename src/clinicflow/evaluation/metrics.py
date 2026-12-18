"""Pure metric helpers (no I/O)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from clinicflow import config as C


def regression_summary(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    err = p - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
    }


def interval_coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def alert_metrics(y_wait, flag, high: float = C.HIGH_WAIT_MINUTES) -> dict:
    """Precision/recall/F1 of a boolean alert against 'actual wait >= high'."""
    truth = np.asarray(y_wait, dtype=float) >= high
    flag = np.asarray(flag, dtype=bool)
    tp = int(np.sum(flag & truth))
    fp = int(np.sum(flag & ~truth))
    fn = int(np.sum(~flag & truth))
    tn = int(np.sum(~flag & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision,
            "recall": recall, "f1": f1, "prevalence": float(truth.mean()) if len(truth) else 0.0}


def tune_cutoff(y_wait, pred_wait, high: float = C.HIGH_WAIT_MINUTES,
                grid=range(30, 66, 5)) -> float:
    """Pick the predicted-wait cutoff that maximises F1 on validation data."""
    y_wait = np.asarray(y_wait, dtype=float)
    pred_wait = np.asarray(pred_wait, dtype=float)
    best, best_f1 = float(high), -1.0
    for cut in grid:
        f1 = alert_metrics(y_wait, pred_wait >= cut, high)["f1"]
        if f1 > best_f1:
            best, best_f1 = float(cut), f1
    return best


def subgroup_mae(frame: pd.DataFrame, by: str, target: str, preds: dict[str, str]) -> pd.DataFrame:
    """MAE per subgroup for several prediction columns (rows with target present)."""
    f = frame.dropna(subset=[target])
    out = {}
    for label, col in preds.items():
        out[label] = f.groupby(by).apply(
            lambda g: float(np.mean(np.abs(g[col] - g[target]))), include_groups=False)
    res = pd.DataFrame(out)
    res.insert(0, "n", f.groupby(by).size())
    return res
