"""ClinicFlow AI service.

    PYTHONPATH=src uvicorn api.main:app --reload

Environment variables (optional):
    CLINICFLOW_ARTIFACT_DIR  folder holding model_bundle.joblib
    CLINICFLOW_CLEAN_PATH    cleaned hourly CSV the forecaster reads history from
    CLINICFLOW_REPORT_DIR    folder holding metrics.json (shown by /meta)
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import date as Date
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import ForecastResponse, MetaResponse, StaffingResponse
from clinicflow import config as C
from clinicflow.models.predict import ForecastError, Forecaster

log = logging.getLogger("clinicflow.api")
DISCLAIMER = ("Synthetic data and operational planning only. Not a diagnostic or triage tool; "
              "not evidence of real-world accuracy or impact.")
FRONTEND_DIR = C.ROOT / "frontend"


def _summary_metrics(report_dir: Path) -> dict | None:
    path = report_dir / "metrics.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    g, b = "Gradient boosting (final)", "Seasonal naive (baseline)"
    return {
        "demand_mae": {"baseline": m["demand"][b]["mae"], "model": m["demand"][g]["mae"]},
        "wait_mae_min": {"baseline": m["wait"][b]["mae"], "model": m["wait"][g]["mae"]},
        "demand_80_interval_coverage": m["demand"]["interval_80_coverage"],
        "wait_80_interval_coverage": m["wait"]["interval_80_coverage"],
        "alert_f1": {"baseline": m["alerts"][b]["f1"], "model": m["alerts"][g]["f1"]},
    }


def create_app(artifact_dir: Path | None = None, clean_path: Path | None = None,
               report_dir: Path | None = None) -> FastAPI:
    artifact_dir = Path(artifact_dir or os.getenv("CLINICFLOW_ARTIFACT_DIR", C.ARTIFACT_DIR))
    clean_path = Path(clean_path or os.getenv("CLINICFLOW_CLEAN_PATH", C.PROCESSED_DIR / C.CLEAN_FILE))
    report_dir = Path(report_dir or os.getenv("CLINICFLOW_REPORT_DIR", C.REPORT_DIR))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.forecaster = Forecaster(artifact_dir, clean_path)
        log.info("loaded model %s", app.state.forecaster.meta["model_version"])
        yield

    app = FastAPI(title="ClinicFlow AI", version=C.MODEL_VERSION, lifespan=lifespan,
                  description="Day-ahead clinic demand and waiting-time forecasts (synthetic data).")

    def fc() -> Forecaster:
        return app.state.forecaster

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": fc().meta["model_version"]}

    @app.get("/api/meta", response_model=MetaResponse)
    def meta() -> dict:
        return {**fc().info(), "evaluation_summary": _summary_metrics(report_dir), "disclaimer": DISCLAIMER}

    @app.get("/api/forecast", response_model=ForecastResponse)
    def forecast(clinic_id: str, date: Date,
                 planned_staff: int | None = Query(None, ge=1, le=20)) -> dict:
        try:
            result = fc().forecast(clinic_id, pd.Timestamp(date), planned_staff)
        except ForecastError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        log.info("forecast clinic=%s date=%s staff=%s model=%s ts=%s", clinic_id, date, planned_staff,
                 fc().meta["model_version"], pd.Timestamp.now("UTC").isoformat(timespec="seconds"))
        return result

    @app.get("/api/staffing", response_model=StaffingResponse)
    def staffing(clinic_id: str, date: Date) -> dict:
        try:
            return fc().staffing_scenarios(clinic_id, pd.Timestamp(date))
        except ForecastError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()
