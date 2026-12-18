"""Load raw CSV -> validate -> write cleaned copy. Raw files are never edited."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from clinicflow import config as C
from clinicflow.ingestion.validate import validate_hourly


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    validate_hourly(df)
    for col in ("arrivals", "planned_staff", "staff_on_duty", "is_public_holiday", "is_open"):
        df[col] = df[col].astype(int)
    return df.sort_values(["clinic_id", "timestamp"]).reset_index(drop=True)


def load_and_clean(raw_path: Path, clean_path: Path | None = None) -> pd.DataFrame:
    df = clean_frame(pd.read_csv(raw_path))
    if clean_path is not None:
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(clean_path, index=False)
    return df


def read_clean(clean_path: Path) -> pd.DataFrame:
    return clean_frame(pd.read_csv(clean_path))
