"""Validation rules for hourly clinic data (run before any modelling)."""
from __future__ import annotations

import pandas as pd

from clinicflow import config as C

REQUIRED = [
    "timestamp", "clinic_id", "arrivals", "planned_staff", "staff_on_duty",
    "avg_wait_minutes", "rain_mm", "rain_forecast_mm", "is_public_holiday", "is_open",
]
MAX_WAIT_MINUTES = 600.0


class DataValidationError(ValueError):
    """Raised when the dataset breaks one or more validation rules."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


def find_issues(df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}"]

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    if ts.isna().any():
        issues.append(f"{int(ts.isna().sum())} unparseable timestamps")
        return issues
    if (ts != ts.dt.floor("h")).any():
        issues.append("timestamps not aligned to the hour")

    unknown = sorted(set(df["clinic_id"]) - set(C.CLINICS))
    if unknown:
        issues.append(f"unknown clinic ids: {unknown}")

    if df.duplicated(["clinic_id", "timestamp"]).any():
        issues.append(f"{int(df.duplicated(['clinic_id', 'timestamp']).sum())} duplicate clinic/timestamp rows")

    if df["arrivals"].isna().any() or (df["arrivals"] < 0).any():
        issues.append("arrivals must be non-negative and non-null")
    if (df["planned_staff"] < 0).any() or (df["staff_on_duty"] < 0).any():
        issues.append("negative staff counts")

    wait = df["avg_wait_minutes"]
    if ((wait < 0) | (wait > MAX_WAIT_MINUTES)).any():
        issues.append(f"avg_wait_minutes outside [0, {MAX_WAIT_MINUTES:.0f}]")

    closed = df["is_open"] == 0
    if (df.loc[closed, "arrivals"] > 0).any():
        issues.append("arrivals recorded while clinic closed")
    if (df.loc[df["is_open"] == 1, "planned_staff"] < 1).any():
        issues.append("open hours with no planned staff")

    # Every clinic must have a gap-free hourly index (lag features rely on it).
    tmp = df.assign(timestamp=ts).sort_values(["clinic_id", "timestamp"])
    for clinic, g in tmp.groupby("clinic_id"):
        gaps = g["timestamp"].diff().dropna()
        if (gaps != pd.Timedelta(hours=1)).any():
            issues.append(f"{clinic}: gaps or irregular spacing in hourly index")
    return issues


def validate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    issues = find_issues(df)
    if issues:
        raise DataValidationError(issues)
    return df
