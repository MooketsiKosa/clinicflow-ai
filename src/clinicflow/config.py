"""Central configuration for ClinicFlow AI.

Everything here describes a *synthetic* world: three fictional clinics, a
fictional roster and simulated patient arrivals. Nothing is real patient data.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "models" / "artifacts"
REPORT_DIR = ROOT / "reports"

RAW_FILE = "hourly_visits_synthetic.csv"
CLEAN_FILE = "hourly_visits_clean.csv"
BUNDLE_FILE = "model_bundle.joblib"
METADATA_FILE = "metadata.json"

MODEL_VERSION = "0.1.0"
SEED = 42

# ---------------------------------------------------------------- data window
DATA_START = "2026-01-01"
DATA_END = "2026-12-31"
WARMUP_DAYS = 28  # first days lack lag history; excluded from training/eval
TRAIN_END = "2026-07-31"  # train: up to here
VAL_END = "2026-09-30"  # validation: TRAIN_END < d <= VAL_END; test: after

# ------------------------------------------------------------ clinic simulation
OPEN_HOURS = tuple(range(7, 16))  # 07:00-15:59 on open days
SERVICE_RATE_PER_STAFF = 5.0  # patients one nurse can process per hour
HIGH_WAIT_MINUTES = 60.0  # definition of a "high wait" event

CLINICS: dict[str, dict] = {
    "CLN-01": {"name": "Clinic 01 (urban, large)", "base_rate": 22.0, "base_staff": 8},
    "CLN-02": {"name": "Clinic 02 (peri-urban, medium)", "base_rate": 13.0, "base_staff": 5},
    "CLN-03": {"name": "Clinic 03 (rural, small)", "base_rate": 6.0, "base_staff": 3},
}
CLINIC_CODES = {cid: i for i, cid in enumerate(CLINICS)}

# South African public holidays (approximate, hard-coded for the synthetic
# calendar; verify against the official government notice before reuse).
_HOLIDAYS = """
2024-01-01 2024-03-21 2024-03-29 2024-04-01 2024-05-01 2024-05-29 2024-06-17
2024-08-09 2024-09-24 2024-12-16 2024-12-25 2024-12-26
2025-01-01 2025-03-21 2025-04-18 2025-04-21 2025-04-28 2025-05-01 2025-06-16
2025-08-09 2025-09-24 2025-12-16 2025-12-25 2025-12-26
2026-01-01 2026-04-03 2026-04-06 2026-04-27 2026-05-01 2026-06-16
2026-08-10 2026-09-24 2026-12-16 2026-12-25
2027-01-01
""".split()
PUBLIC_HOLIDAYS: frozenset[date] = frozenset(date.fromisoformat(d) for d in _HOLIDAYS)


def is_public_holiday(d: date) -> bool:
    return d in PUBLIC_HOLIDAYS


def is_open_day(d: date) -> bool:
    """Clinics open Monday-Friday except public holidays."""
    return d.weekday() < 5 and d not in PUBLIC_HOLIDAYS


def previous_weekday_was_holiday(d: date) -> bool:
    """True when the previous Mon-Fri day was a public holiday (demand rebound)."""
    prev = d - timedelta(days=1)
    while prev.weekday() >= 5:
        prev -= timedelta(days=1)
    return prev in PUBLIC_HOLIDAYS
