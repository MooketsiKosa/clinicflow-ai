import numpy as np
import pandas as pd
import pytest

from clinicflow import config as C
from clinicflow.ingestion.synthetic import generate_hourly_visits
from clinicflow.ingestion.validate import DataValidationError, find_issues
from clinicflow.preprocessing.clean import clean_frame


@pytest.fixture(scope="module")
def small():
    return generate_hourly_visits("2024-01-01", "2024-02-29", seed=1)


def test_generator_is_deterministic(small):
    again = generate_hourly_visits("2024-01-01", "2024-02-29", seed=1)
    pd.testing.assert_frame_equal(small, again)


def test_generated_data_passes_validation(small):
    assert find_issues(small) == []
    assert (small["data_source"] == "synthetic").all()


def test_closed_hours_and_weekends_have_no_arrivals(small):
    closed = small[small["is_open"] == 0]
    assert (closed["arrivals"] == 0).all()
    weekend = small[small["timestamp"].dt.dayofweek >= 5]
    assert (weekend["is_open"] == 0).all()


def test_validator_catches_problems(small):
    dup = pd.concat([small, small.iloc[[0]]])
    assert any("duplicate" in i for i in find_issues(dup))
    neg = small.copy(); neg.loc[10, "arrivals"] = -3
    assert any("non-negative" in i for i in find_issues(neg))
    gap = small.drop(index=100)
    assert any("gaps" in i for i in find_issues(gap))
    wait = small.copy(); wait.loc[small["is_open"].idxmax(), "avg_wait_minutes"] = 5000
    assert any("avg_wait_minutes" in i for i in find_issues(wait))
    with pytest.raises(DataValidationError):
        clean_frame(dup)


def test_holiday_calendar_helpers():
    from datetime import date
    assert C.is_public_holiday(date(2025, 12, 25))
    assert not C.is_open_day(date(2025, 12, 25))
    assert C.previous_weekday_was_holiday(date(2025, 12, 29))  # Mon after Fri 26 Dec
