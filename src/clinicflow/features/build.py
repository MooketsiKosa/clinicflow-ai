"""Feature engineering for the 24-hour-ahead forecasting task.

Forecast setting: at the end of day D-1 the planner wants, for every open hour of
day D, the expected arrivals and average waiting time.

Known when the forecast is made:
  * calendar (hour, weekday, month, holiday rebound, month-start window)
  * the planned roster for day D (``planned_staff``)
  * a rain *forecast* for day D
  * everything that happened on days <= D-1 (lags >= 24h)

NOT known (and therefore never used as features): actual arrivals, actual
waiting time, actual staff on duty (absences) and actual rain on day D.
"""
from __future__ import annotations

import pandas as pd

from clinicflow import config as C

LAGS = (24, 168, 336, 504)

FEATURES = [
    "clinic_code", "hour", "dow", "month", "day_of_month",
    "is_month_start_window", "is_day_after_holiday",
    "planned_staff", "rain_forecast_mm",
    "arrivals_lag_24", "arrivals_lag_168", "arrivals_lag_336", "arrivals_lag_504",
    "arrivals_mean_same_dow_3w",
    "wait_lag_24", "wait_lag_168", "wait_mean_same_dow_3w",
    "last_open_day_total", "last_open_day_mean_wait",
]
CATEGORICAL = ["clinic_code"]


def _assert_complete(df: pd.DataFrame) -> None:
    for clinic, g in df.groupby("clinic_id"):
        if not (g["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all():
            raise ValueError(f"{clinic}: hourly index must be complete for lag features")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with calendar and lag features added (sorted by clinic, time).

    All lag/rolling features look back at least 24 hours, so a row's features never
    depend on data from its own day or later (verified in tests/test_features.py).
    """
    df = df.sort_values(["clinic_id", "timestamp"]).reset_index(drop=True).copy()
    _assert_complete(df)
    ts = df["timestamp"]
    df["date"] = ts.dt.normalize()
    df["hour"] = ts.dt.hour
    df["dow"] = ts.dt.dayofweek
    df["month"] = ts.dt.month
    df["day_of_month"] = ts.dt.day
    df["is_month_start_window"] = (df["day_of_month"] <= 5).astype(int)
    rebound = {d: int(C.previous_weekday_was_holiday(d.date())) for d in df["date"].unique()}
    df["is_day_after_holiday"] = df["date"].map(rebound).astype(int)
    df["clinic_code"] = df["clinic_id"].map(C.CLINIC_CODES).astype(int)

    g = df.groupby("clinic_id", sort=False)
    for k in LAGS:
        df[f"arrivals_lag_{k}"] = g["arrivals"].shift(k)
    df["arrivals_mean_same_dow_3w"] = df[[f"arrivals_lag_{k}" for k in (168, 336, 504)]].mean(axis=1)

    wait = {k: g["avg_wait_minutes"].shift(k) for k in (24, 168, 336, 504)}
    df["wait_lag_24"] = wait[24]
    df["wait_lag_168"] = wait[168]
    df["wait_mean_same_dow_3w"] = pd.concat([wait[168], wait[336], wait[504]], axis=1).mean(axis=1)

    # Most recent *open* day strictly before this date (skips weekends/holidays).
    grp = df.groupby(["clinic_id", "date"])
    daily = pd.DataFrame({
        "total": grp["arrivals"].sum(min_count=1),
        "mean_wait": grp["avg_wait_minutes"].mean(),
        "open": grp["is_open"].max(),
    })
    daily["total"] = daily["total"].where(daily["open"] == 1)
    daily["mean_wait"] = daily["mean_wait"].where(daily["open"] == 1)
    last = daily.groupby(level=0)[["total", "mean_wait"]].ffill().groupby(level=0).shift(1)
    last = last.rename(columns={"total": "last_open_day_total", "mean_wait": "last_open_day_mean_wait"})
    df = df.merge(last.reset_index(), on=["clinic_id", "date"], how="left")
    return df


def make_future_rows(clean: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Placeholder rows (targets unknown) for the day after the last observed day."""
    day = pd.Timestamp(day).normalize()
    open_day = C.is_open_day(day.date())
    rows = []
    for clinic_id, spec in C.CLINICS.items():
        for hour in range(24):
            is_open = int(open_day and hour in C.OPEN_HOURS)
            rows.append({
                "timestamp": day + pd.Timedelta(hours=hour),
                "clinic_id": clinic_id,
                "arrivals": float("nan"),
                "planned_staff": spec["base_staff"] if is_open else 0,
                "staff_on_duty": float("nan"),
                "avg_wait_minutes": float("nan"),
                "rain_mm": float("nan"),
                "rain_forecast_mm": 0.0,
                "is_public_holiday": int(C.is_public_holiday(day.date())),
                "is_open": is_open,
                "data_source": "forecast",
            })
    return pd.DataFrame(rows)
