"""Serving-time forecaster: loads the saved bundle and produces day-ahead forecasts."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clinicflow import config as C
from clinicflow.features.build import FEATURES, build_features, make_future_rows
from clinicflow.preprocessing.clean import read_clean

MAX_STAFF_SCENARIO = 12


class ForecastError(ValueError):
    """Raised for unsupported clinic/date requests."""


class Forecaster:
    def __init__(self, artifact_dir: Path, clean_path: Path):
        bundle = joblib.load(Path(artifact_dir) / C.BUNDLE_FILE)
        self.models = bundle["models"]
        self.meta = bundle["meta"]
        clean = read_clean(Path(clean_path))
        self.first_date = clean["timestamp"].min().normalize()
        self.last_date = clean["timestamp"].max().normalize()
        self.next_date = self.last_date + pd.Timedelta(days=1)
        # Features for history + the single supported future day, computed once.
        full = pd.concat([clean, make_future_rows(clean, self.next_date)], ignore_index=True)
        self.frame = build_features(full)
        self.alert_cutoff = float(self.meta["alert_cutoff_minutes"])

    # ------------------------------------------------------------------ info
    def split_of(self, day: pd.Timestamp) -> str:
        p = self.meta["periods"]
        if day > self.last_date:
            return "future"
        if day <= pd.Timestamp(p["train"][1]):
            return "train"
        if day <= pd.Timestamp(p["validation"][1]):
            return "validation"
        return "test"

    def info(self) -> dict:
        return {
            "model_version": self.meta["model_version"],
            "data_source": self.meta["data_source"],
            "first_date": str(self.first_date.date()),
            "last_date": str(self.last_date.date()),
            "forecastable_until": str(self.next_date.date()),
            "periods": self.meta["periods"],
            "high_wait_minutes": self.meta["high_wait_minutes"],
            "alert_cutoff_minutes": self.alert_cutoff,
            "clinics": [{"id": k, "name": v["name"], "base_staff": v["base_staff"]} for k, v in C.CLINICS.items()],
        }

    # -------------------------------------------------------------- internals
    def _day_rows(self, clinic_id: str, day: pd.Timestamp) -> pd.DataFrame:
        if clinic_id not in C.CLINICS:
            raise ForecastError(f"unknown clinic '{clinic_id}'")
        if not (self.first_date <= day <= self.next_date):
            raise ForecastError(
                f"date must be between {self.first_date.date()} and {self.next_date.date()} "
                "(lag features need yesterday's data)")
        f = self.frame
        return f[(f["clinic_id"] == clinic_id) & (f["date"] == day) & (f["is_open"] == 1)].copy()

    def _predict(self, rows: pd.DataFrame, staff_override: int | None = None) -> pd.DataFrame:
        """Demand always uses the planned roster; only waiting time responds to a roster override
        (changing the roster must not change how many patients walk in)."""
        X = rows[FEATURES]
        Xw = X.assign(planned_staff=int(staff_override)) if staff_override is not None else X
        out = rows[["hour", "planned_staff"]].copy()
        if staff_override is not None:
            out["planned_staff"] = int(staff_override)
        d, w = self.models["demand"], self.models["wait"]
        dp = np.clip(d["point"].predict(X), 0, None)
        wp = np.clip(w["point"].predict(Xw), 0, None)
        out["predicted_arrivals"] = dp
        out["arrivals_p10"] = np.minimum(np.clip(d["q10"].predict(X), 0, None), dp)
        out["arrivals_p90"] = np.maximum(np.clip(d["q90"].predict(X), 0, None), dp)
        out["predicted_wait_min"] = wp
        out["wait_p10"] = np.minimum(np.clip(w["q10"].predict(Xw), 0, None), wp)
        out["wait_p90"] = np.maximum(np.clip(w["q90"].predict(Xw), 0, None), wp)
        out["high_wait_alert"] = wp >= self.alert_cutoff
        out["high_wait_risk"] = out["wait_p90"] >= C.HIGH_WAIT_MINUTES
        out["actual_arrivals"] = rows["arrivals"].to_numpy()
        out["actual_wait_min"] = rows["avg_wait_minutes"].to_numpy()
        return out

    # ----------------------------------------------------------------- public
    def forecast(self, clinic_id: str, day: pd.Timestamp, planned_staff: int | None = None) -> dict:
        day = pd.Timestamp(day).normalize()
        rows = self._day_rows(clinic_id, day)
        hours = []
        if not rows.empty:
            for rec in self._predict(rows, planned_staff).to_dict("records"):
                hours.append({k: (None if isinstance(v, float) and np.isnan(v) else
                                  (round(float(v), 1) if isinstance(v, (float, np.floating)) else
                                   (bool(v) if isinstance(v, (bool, np.bool_)) else int(v))))
                              for k, v in rec.items()})
        return {
            "clinic_id": clinic_id,
            "date": str(day.date()),
            "is_open_day": not rows.empty,
            "evaluation_split": self.split_of(day),
            "planned_staff_override": planned_staff,
            "hours": hours,
            "summary": self._summary(hours),
        }

    @staticmethod
    def _summary(hours: list[dict]) -> dict:
        if not hours:
            return {"total_predicted_arrivals": 0.0, "peak_hour": None, "max_predicted_wait_min": None,
                    "alert_hours": 0}
        peak = max(hours, key=lambda h: h["predicted_arrivals"])
        return {
            "total_predicted_arrivals": round(sum(h["predicted_arrivals"] for h in hours), 1),
            "peak_hour": peak["hour"],
            "max_predicted_wait_min": max(h["predicted_wait_min"] for h in hours),
            "alert_hours": sum(h["high_wait_alert"] for h in hours),
        }

    def staffing_scenarios(self, clinic_id: str, day: pd.Timestamp) -> dict:
        """What-if table: predicted worst-hour wait for each roster size (model-based)."""
        day = pd.Timestamp(day).normalize()
        base = self._day_rows(clinic_id, day)
        table = []
        if not base.empty:
            # One batched prediction for every roster size, using only the wait point model.
            sizes = list(range(1, MAX_STAFF_SCENARIO + 1))
            stacked = pd.concat([base.assign(planned_staff=s) for s in sizes], ignore_index=True)
            wait = np.clip(self.models["wait"]["point"].predict(stacked[FEATURES]), 0, None)
            stacked = stacked.assign(wait=wait)
            for staff in sizes:
                w = stacked.loc[stacked["planned_staff"] == staff, "wait"]
                table.append({
                    "planned_staff": staff,
                    "max_predicted_wait_min": round(float(w.max()), 1),
                    "alert_hours": int((w >= self.alert_cutoff).sum()),
                })
        ok = [t for t in table if t["alert_hours"] == 0]
        return {
            "clinic_id": clinic_id, "date": str(day.date()), "scenarios": table,
            "smallest_roster_without_alerts": ok[0]["planned_staff"] if ok else None,
            "caveat": ("Model-based what-if on synthetic data. In the simulator rosters vary independently of "
                       "demand, so the staffing effect is identifiable; with real data it would be confounded "
                       "and must not be read as causal."),
        }
