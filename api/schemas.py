from __future__ import annotations

from pydantic import BaseModel, Field


class HourForecast(BaseModel):
    hour: int
    planned_staff: int
    predicted_arrivals: float
    arrivals_p10: float
    arrivals_p90: float
    predicted_wait_min: float
    wait_p10: float
    wait_p90: float
    high_wait_alert: bool = Field(description="predicted wait >= validation-tuned alert cutoff")
    high_wait_risk: bool = Field(description="90% upper bound of predicted wait >= 60 min")
    actual_arrivals: float | None = None
    actual_wait_min: float | None = None


class DaySummary(BaseModel):
    total_predicted_arrivals: float
    peak_hour: int | None
    max_predicted_wait_min: float | None
    alert_hours: int


class ForecastResponse(BaseModel):
    clinic_id: str
    date: str
    is_open_day: bool
    evaluation_split: str = Field(description="train | validation | test | future; train/validation dates are in-sample")
    planned_staff_override: int | None
    hours: list[HourForecast]
    summary: DaySummary


class ScenarioRow(BaseModel):
    planned_staff: int
    max_predicted_wait_min: float
    alert_hours: int


class StaffingResponse(BaseModel):
    clinic_id: str
    date: str
    scenarios: list[ScenarioRow]
    smallest_roster_without_alerts: int | None
    caveat: str


class ClinicInfo(BaseModel):
    id: str
    name: str
    base_staff: int


class MetaResponse(BaseModel):
    model_version: str
    data_source: str
    first_date: str
    last_date: str
    forecastable_until: str
    periods: dict
    high_wait_minutes: float
    alert_cutoff_minutes: float
    clinics: list[ClinicInfo]
    evaluation_summary: dict | None = None
    disclaimer: str
