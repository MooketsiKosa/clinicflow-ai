"""Evaluation report: metrics.json, markdown report and figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from clinicflow import config as C  # noqa: E402
from clinicflow.evaluation.metrics import (  # noqa: E402
    alert_metrics, interval_coverage, regression_summary, subgroup_mae, tune_cutoff)

METHODS = {"Seasonal naive (baseline)": "base", "Ridge regression": "ridge", "Gradient boosting (final)": None}


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx in df.index:
        cells = [str(idx)]
        for col in df.columns:
            v = df.at[idx, col]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _cols(name: str, prefix: str | None) -> str:
    return f"pred_{name}" if prefix is None else f"{prefix}_{name}"


def compute_metrics(val: pd.DataFrame, test: pd.DataFrame) -> dict:
    out: dict = {"demand": {}, "wait": {}, "alerts": {}}
    t_w = test.dropna(subset=["avg_wait_minutes"])
    v_w = val.dropna(subset=["avg_wait_minutes"])
    for label, prefix in METHODS.items():
        out["demand"][label] = regression_summary(test["arrivals"], test[_cols("demand", prefix)])
        out["wait"][label] = regression_summary(t_w["avg_wait_minutes"], t_w[_cols("wait", prefix)])
        # alert cutoff is tuned on validation predictions, then applied unchanged to test
        cut = tune_cutoff(v_w["avg_wait_minutes"], v_w[_cols("wait", prefix)])
        m = alert_metrics(t_w["avg_wait_minutes"], t_w[_cols("wait", prefix)] >= cut)
        m["cutoff_minutes"] = cut
        out["alerts"][label] = m
    out["demand"]["interval_80_coverage"] = interval_coverage(
        test["arrivals"], test["pred_demand_q10"], test["pred_demand_q90"])
    out["wait"]["interval_80_coverage"] = interval_coverage(
        t_w["avg_wait_minutes"], t_w["pred_wait_q10"], t_w["pred_wait_q90"])
    risk = alert_metrics(t_w["avg_wait_minutes"], t_w["pred_wait_q90"] >= C.HIGH_WAIT_MINUTES)
    risk["rule"] = "upper (90%) bound of predicted wait >= 60 min"
    out["alerts"]["Gradient boosting upper-bound rule"] = risk
    return out


def _figures(test: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    first_clinic = next(iter(C.CLINICS))
    wk = test[(test["clinic_id"] == first_clinic)]
    start = wk["date"].min()
    wk = wk[(wk["date"] >= start) & (wk["date"] < start + pd.Timedelta(days=7))]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    x = np.arange(len(wk))
    axes[0].fill_between(x, wk["pred_demand_q10"], wk["pred_demand_q90"], color="0.85", label="80% interval")
    axes[0].plot(x, wk["arrivals"], color="black", lw=1.2, label="actual")
    axes[0].plot(x, wk["pred_demand"], color="tab:blue", lw=1.2, label="forecast")
    axes[0].set_ylabel("arrivals / hour"); axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"{first_clinic}: first test week (open hours only, synthetic data)")
    axes[1].fill_between(x, wk["pred_wait_q10"], wk["pred_wait_q90"], color="0.85")
    axes[1].plot(x, wk["avg_wait_minutes"], color="black", lw=1.2)
    axes[1].plot(x, wk["pred_wait"], color="tab:blue", lw=1.2)
    axes[1].axhline(C.HIGH_WAIT_MINUTES, color="tab:red", ls="--", lw=1)
    axes[1].set_ylabel("avg wait (min)"); axes[1].set_xlabel("open hours in sequence")
    fig.tight_layout(); fig.savefig(fig_dir / "forecast_vs_actual_week.png", dpi=130); plt.close(fig)

    tw = test.dropna(subset=["avg_wait_minutes"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].hist(test["pred_demand"] - test["arrivals"], bins=40, color="0.4")
    axes[0].set_title("Demand residuals (pred - actual)")
    axes[1].hist(tw["pred_wait"] - tw["avg_wait_minutes"], bins=40, color="0.4")
    axes[1].set_title("Wait residuals (minutes)")
    axes[2].scatter(tw["avg_wait_minutes"], tw["pred_wait"], s=4, alpha=0.3, color="0.2")
    lim = [0, max(tw["avg_wait_minutes"].max(), tw["pred_wait"].max())]
    axes[2].plot(lim, lim, color="tab:red", lw=1)
    axes[2].set_xlabel("actual wait"); axes[2].set_ylabel("predicted wait"); axes[2].set_title("Wait: predicted vs actual")
    fig.tight_layout(); fig.savefig(fig_dir / "residuals.png", dpi=130); plt.close(fig)


def write_report(result: dict, raw: pd.DataFrame, report_dir: Path) -> dict:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    val, test, meta = result["val"], result["test"], result["bundle"]["meta"]
    metrics = compute_metrics(val, test)
    _figures(test, report_dir / "figures")
    (report_dir / "metrics.json").write_text(json.dumps({"model_version": meta["model_version"], **metrics}, indent=2))

    preds_d = {"Baseline": "base_demand", "Ridge": "ridge_demand", "GBM": "pred_demand"}
    preds_w = {"Baseline": "base_wait", "Ridge": "ridge_wait", "GBM": "pred_wait"}
    test = test.assign(dow_name=test["dow"].map(dict(enumerate("Mon Tue Wed Thu Fri Sat Sun".split()))),
                       day_after_holiday=test["is_day_after_holiday"].map({0: "no", 1: "yes"}))

    def reg_table(key: str) -> pd.DataFrame:
        rows = {k: v for k, v in metrics[key].items() if isinstance(v, dict)}
        df = pd.DataFrame(rows).T[["n", "mae", "rmse", "bias"]]
        df["n"] = df["n"].astype(int)
        df.index.name = "Method"
        return df

    alert_rows = {k: {"cutoff (min)": v.get("cutoff_minutes", C.HIGH_WAIT_MINUTES), "precision": v["precision"],
                      "recall": v["recall"], "F1": v["f1"], "TP": v["tp"], "FP": v["fp"], "FN": v["fn"]}
                  for k, v in metrics["alerts"].items()}
    alert_df = pd.DataFrame(alert_rows).T
    alert_df.index.name = "Method"
    for c in ("TP", "FP", "FN"):
        alert_df[c] = alert_df[c].astype(int)

    sub_clinic = subgroup_mae(test, "clinic_id", "arrivals", preds_d)
    sub_clinic_w = subgroup_mae(test, "clinic_id", "avg_wait_minutes", preds_w)
    sub_hour = subgroup_mae(test, "hour", "avg_wait_minutes", preds_w)
    sub_hol = subgroup_mae(test, "day_after_holiday", "arrivals", preds_d)
    for t in (sub_clinic, sub_clinic_w, sub_hour, sub_hol):
        t["n"] = t["n"].astype(int)

    worst = test.assign(abs_err=(test["pred_wait"] - test["avg_wait_minutes"]).abs()) \
        .dropna(subset=["abs_err"]).nlargest(8, "abs_err")
    worst_tbl = worst[["timestamp", "clinic_id", "planned_staff", "arrivals", "pred_demand",
                       "avg_wait_minutes", "pred_wait"]].copy()
    worst_tbl["timestamp"] = worst_tbl["timestamp"].astype(str)
    worst_tbl = worst_tbl.round(1).set_index("timestamp")

    p = meta["periods"]
    gbm_alert_prev = metrics["alerts"]["Gradient boosting (final)"]["prevalence"]
    md = f"""# ClinicFlow AI - model evaluation report

> **All data is synthetic.** Results describe how well models recover patterns that were
> *built into the simulator*. They are not evidence of real-world accuracy, and nothing here
> shows that the tool reduces waiting times.

## 1. Dataset
* Source: `clinicflow.ingestion.synthetic` (seed {meta['seed']}); licence: generated, no third-party data.
* Three fictional clinics, hourly records, {C.DATA_START} to {C.DATA_END}; clinics open Mon-Fri 07:00-15:59, closed on public holidays.
* Rows used for modelling (open hours after a {C.WARMUP_DAYS}-day lag warm-up): train {p['rows']['train']:,}, validation {p['rows']['validation']:,}, test {p['rows']['test']:,}.
* Raw file SHA-256: `{meta['raw_data_sha256']}`
* Limitations: simulator effects (weekday, winter peak, month-start, post-holiday rebound, rain) are assumptions; no real patient mix, no walk-outs beyond a 240-minute cap, no appointment system.

## 2. Task and split
Forecast, 24 hours ahead, hourly arrivals and average waiting time for each open hour. Features use only information available
at the end of the previous day (calendar, planned roster, rain forecast, lagged history >= 24 h). Chronological split:
train {p['train'][0]} to {p['train'][1]}; validation {p['validation'][0]} to {p['validation'][1]} (hyper-parameters and alert cutoffs);
test {p['test'][0]} to {p['test'][1]} (scored once, after refitting on train+validation).
The test window is Oct-Dec only, so it does **not** cover the winter demand peak.

## 3. Models
Baseline: same clinic and hour one week earlier (fallbacks: 3-week same-weekday mean, then training mean).
Alternative: Ridge regression. Final: histogram gradient boosting (hyper-parameters chosen on validation:
demand `{meta['hyperparameters']['demand']}`, wait `{meta['hyperparameters']['wait']}`), plus 10%/90% quantile models
for an 80% band. The wait model is constrained so that more planned staff can never increase predicted wait.

## 4. Demand forecast (test)
{md_table(reg_table('demand'))}

80% interval coverage (target about 0.80): **{metrics['demand']['interval_80_coverage']:.3f}**

## 5. Waiting-time forecast (test)
{md_table(reg_table('wait'))}

80% interval coverage (target about 0.80): **{metrics['wait']['interval_80_coverage']:.3f}**

## 6. High-wait alerts (actual wait >= {C.HIGH_WAIT_MINUTES:.0f} min; test prevalence {gbm_alert_prev:.1%})
Cutoffs were tuned on validation data and applied unchanged to test. A false alarm costs a manager a
roster check; a missed alert means an unprepared clinic, so recall matters - the upper-bound rule trades precision for recall.

{md_table(alert_df)}

## 7. Error analysis
Demand MAE by clinic (patients/hour):

{md_table(sub_clinic)}

Waiting-time MAE by clinic (minutes):

{md_table(sub_clinic_w)}

Demand MAE after a public holiday vs other days:

{md_table(sub_hol)}

Waiting-time MAE by hour of day (minutes):

{md_table(sub_hour)}

Largest waiting-time errors on test:

{md_table(worst_tbl, '{:.1f}')}

Figures: `reports/figures/forecast_vs_actual_week.png`, `reports/figures/residuals.png`.

## 8. Reproducibility
Python {meta['versions']['python']}, scikit-learn {meta['versions']['scikit-learn']}, pandas {meta['versions']['pandas']},
numpy {meta['versions']['numpy']}. Run `python -m clinicflow.pipeline` to regenerate data, models and this report.

## 9. Intended and prohibited use
Intended: classroom/portfolio demonstration of operational forecasting for clinic planning with synthetic data.
Prohibited: triage, diagnosis, treatment decisions, individual patient prioritisation, or any claim of real impact without a
properly evaluated pilot using de-identified data under appropriate governance (POPIA).
"""
    (report_dir / "evaluation_report.md").write_text(md)
    return metrics
