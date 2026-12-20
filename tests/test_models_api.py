import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from clinicflow import config as C
from clinicflow.monitoring import population_stability_index


def test_final_models_beat_baseline(trained):
    m = trained["result"]["metrics"]
    g, b = "Gradient boosting (final)", "Seasonal naive (baseline)"
    assert m["demand"][g]["mae"] < m["demand"][b]["mae"]
    assert m["wait"][g]["mae"] < m["wait"][b]["mae"]


def test_artifacts_and_reports_written(trained):
    root = trained["root"]
    assert (root / "artifacts" / C.BUNDLE_FILE).exists()
    meta = json.loads((root / "artifacts" / C.METADATA_FILE).read_text())
    assert meta["data_source"] == "synthetic" and meta["raw_data_sha256"]
    assert (root / "reports" / "evaluation_report.md").exists()
    assert (root / "reports" / "figures" / "residuals.png").exists()


def test_splits_are_chronological(trained):
    p = trained["result"]["bundle"]["meta"]["periods"]
    assert p["train"][1] < p["validation"][0] <= p["validation"][1] < p["test"][0]


def test_wait_is_monotone_in_staff(trained):
    bundle = joblib.load(trained["root"] / "artifacts" / C.BUNDLE_FILE)
    test = trained["result"]["test"]
    from clinicflow.features.build import FEATURES, build_features
    clean = pd.read_csv(trained["root"] / "data" / "processed" / C.CLEAN_FILE, parse_dates=["timestamp"])
    feats = build_features(clean)
    rows = feats[(feats["is_open"] == 1) & (feats["date"] > C.VAL_END)].head(200).copy()
    waits = []
    for staff in (2, 4, 6, 8, 10):
        rows["planned_staff"] = staff
        waits.append(bundle["models"]["wait"]["point"].predict(rows[FEATURES]))
    for lo, hi in zip(waits[:-1], waits[1:]):
        assert np.all(hi <= lo + 1e-9)


@pytest.fixture(scope="module")
def client(trained):
    root = trained["root"]
    app = create_app(root / "artifacts", root / "data" / "processed" / C.CLEAN_FILE, root / "reports")
    with TestClient(app) as c:
        yield c


def test_health_and_meta(client):
    assert client.get("/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert len(meta["clinics"]) == 3 and "Synthetic" in meta["disclaimer"]
    assert meta["evaluation_summary"]["demand_mae"]["model"] > 0


def test_forecast_shape_and_ordering(client):
    r = client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2026-12-14"})
    assert r.status_code == 200
    body = r.json()
    assert body["is_open_day"] and len(body["hours"]) == len(C.OPEN_HOURS)
    assert body["evaluation_split"] == "test"
    for h in body["hours"]:
        assert h["arrivals_p10"] <= h["predicted_arrivals"] <= h["arrivals_p90"]
        assert h["wait_p10"] <= h["predicted_wait_min"] <= h["wait_p90"]


def test_future_and_closed_days(client):
    r = client.get("/api/forecast", params={"clinic_id": "CLN-02", "date": "2027-01-01"}).json()
    assert r["is_open_day"] is False and r["hours"] == []  # public holiday
    assert client.get("/api/staffing", params={"clinic_id": "CLN-02", "date": "2027-01-01"}).json()["scenarios"] == []


def test_validation_errors(client):
    assert client.get("/api/forecast", params={"clinic_id": "NOPE", "date": "2026-12-14"}).status_code == 400
    assert client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2027-02-01"}).status_code == 400
    assert client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "bad"}).status_code == 422
    assert client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2026-12-14", "planned_staff": 0}).status_code == 422


def test_more_staff_never_raises_predicted_wait(client):
    waits = [client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2026-12-14", "planned_staff": s})
             .json()["summary"]["max_predicted_wait_min"] for s in (4, 6, 8, 10)]
    assert waits == sorted(waits, reverse=True)


def test_frontend_served(client):
    assert "ClinicFlow AI" in client.get("/").text


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert population_stability_index(a, rng.normal(0, 1, 5000)) < 0.1
    assert population_stability_index(a, rng.normal(2, 1, 5000)) > 0.25


def test_roster_override_changes_wait_but_not_demand(client):
    a = client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2026-12-14"}).json()
    b = client.get("/api/forecast", params={"clinic_id": "CLN-01", "date": "2026-12-14", "planned_staff": 3}).json()
    assert [h["predicted_arrivals"] for h in a["hours"]] == [h["predicted_arrivals"] for h in b["hours"]]
    assert all(h["planned_staff"] == 3 for h in b["hours"])
    assert b["summary"]["max_predicted_wait_min"] >= a["summary"]["max_predicted_wait_min"]
