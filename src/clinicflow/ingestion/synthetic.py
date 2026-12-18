"""Synthetic hourly clinic-visit generator.

The simulation is deliberately simple and fully documented so that results can
be interpreted honestly:

* Arrivals ~ Poisson(rate) where rate = clinic base rate x hour-of-day profile x
  weekday factor x season (winter peak) x month-start window x post-holiday
  rebound x rain effect x daily noise.
* Nurses are rostered in advance (``planned_staff``, randomly varied around a
  clinic baseline) and ~12% of the time one is absent (never below 2 on duty) (``staff_on_duty``).
* Waiting time comes from a simple backlog model: patients queue when arrivals
  exceed capacity (staff x 5 patients/hour); backlog resets at closing time.

None of this is real patient data and none of the effect sizes are estimates of
real-world behaviour.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from clinicflow import config as C

HOUR_PROFILE = dict(zip(C.OPEN_HOURS, [1.5, 1.9, 1.6, 1.3, 1.1, 1.0, 0.9, 0.8, 0.6]))
DOW_FACTOR = {0: 1.25, 1: 1.05, 2: 1.0, 3: 0.95, 4: 0.9}
MAX_SIM_WAIT = 240.0  # patients give up / are fast-tracked beyond this
SEASON = {1: 0.95, 6: 1.2, 7: 1.25, 8: 1.2, 12: 0.9}

COLUMNS = [
    "timestamp", "clinic_id", "arrivals", "planned_staff", "staff_on_duty",
    "avg_wait_minutes", "rain_mm", "rain_forecast_mm", "is_public_holiday",
    "is_open", "data_source",
]


def generate_hourly_visits(start: str = C.DATA_START, end: str = C.DATA_END,
                           seed: int = C.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")

    # Weather is shared by all clinics; the forecast is the truth plus noise.
    weather: dict[pd.Timestamp, tuple[float, float]] = {}
    for d in days:
        p_rain = 0.35 if d.month in (11, 12, 1, 2, 3) else 0.06
        rain = float(rng.exponential(8.0)) if rng.random() < p_rain else 0.0
        forecast = max(0.0, rain + float(rng.normal(0, 2.5)))
        weather[d] = (round(rain, 1), round(forecast, 1))

    records: list[tuple] = []
    for clinic_id, spec in C.CLINICS.items():
        for d in days:
            dd = d.date()
            open_day = C.is_open_day(dd)
            rain, rain_fc = weather[d]
            holiday = int(C.is_public_holiday(dd))
            planned = staff = 0
            day_factor = 0.0
            if open_day:
                planned = max(2, spec["base_staff"] + int(rng.choice([-1, 0, 0, 1])))
                staff = planned - int(planned >= 3 and rng.random() < 0.12)
                day_factor = (
                    DOW_FACTOR[d.dayofweek]
                    * SEASON.get(d.month, 1.0)
                    * (1.12 if d.day <= 5 else 1.0)
                    * (1.25 if C.previous_weekday_was_holiday(dd) else 1.0)
                    * (0.9 if rain > 5 else 1.0)
                    * float(rng.lognormal(0, 0.08))
                )
            backlog = 0.0
            for hour in range(24):
                ts = d + pd.Timedelta(hours=hour)
                if open_day and hour in HOUR_PROFILE:
                    lam = spec["base_rate"] * HOUR_PROFILE[hour] * day_factor
                    arrivals = int(rng.poisson(lam))
                    cap = staff * C.SERVICE_RATE_PER_STAFF * float(rng.normal(1.0, 0.05))
                    served = min(backlog + arrivals, cap)
                    wait = np.nan
                    if arrivals > 0:
                        wait = 8.0 + 45.0 * (backlog + 0.5 * arrivals) / cap + float(rng.normal(0, 4))
                        wait = round(min(max(3.0, wait), MAX_SIM_WAIT), 1)
                    backlog = backlog + arrivals - served
                    records.append((ts, clinic_id, arrivals, planned, staff, wait,
                                    rain, rain_fc, holiday, 1, "synthetic"))
                else:
                    records.append((ts, clinic_id, 0, 0, 0, np.nan,
                                    rain, rain_fc, holiday, 0, "synthetic"))
    return pd.DataFrame.from_records(records, columns=COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic clinic visits")
    parser.add_argument("--start", default=C.DATA_START)
    parser.add_argument("--end", default=C.DATA_END)
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--out", default=str(C.RAW_DIR / C.RAW_FILE))
    args = parser.parse_args()
    df = generate_hourly_visits(args.start, args.end, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
