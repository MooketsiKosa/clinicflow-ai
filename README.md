# ClinicFlow AI

Day-ahead forecasts of **patient arrivals** and **average waiting time** for each open hour of a clinic day, with an uncertainty band, high-wait alerts and a "what if we roster more nurses?" view.

> **Synthetic data only.** Three fictional clinics, simulated visits. This is an operational-planning prototype, not a triage or diagnostic tool, and nothing here shows that it reduces real waiting times. See [`model_card.md`](model_card.md).

## The problem
Public clinics in South Africa often face long queues, and rosters are set before anyone knows how busy tomorrow will be. A manager needs to know *which hours* are likely to overload the clinic and whether a different roster would help. This project is a decision-support prototype for that question.

## What it does
| Piece | Where |
|---|---|
| Synthetic hourly clinic data generator (documented assumptions) | `src/clinicflow/ingestion/synthetic.py` |
| Validation (gaps, duplicates, impossible values) and cleaning | `src/clinicflow/ingestion/validate.py`, `src/clinicflow/preprocessing/clean.py` |
| Leakage-safe features (calendar, roster, rain forecast, lags >= 24 h) | `src/clinicflow/features/build.py` |
| Models: seasonal-naive baseline, Ridge, gradient boosting + 10/90% quantile models | `src/clinicflow/models/train.py` |
| Evaluation report, figures, metrics | `src/clinicflow/evaluation/`, output in `reports/` |
| FastAPI service | `api/` |
| Dashboard | `frontend/index.html` (served at `/`) |
| Drift check (PSI) | `src/clinicflow/monitoring.py` |
| Tests (20) incl. a leakage test | `tests/` |
| Docker, Compose, CI | `Dockerfile`, `deployment/`, `.github/workflows/ci.yml` |

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"

python -m clinicflow.pipeline    # generate data -> validate -> features -> train -> evaluate
python -m pytest -q              # 20 tests
uvicorn api.main:app --reload    # open http://127.0.0.1:8000
```
Docker: `docker compose -f deployment/docker-compose.yml up --build` (the image generates data and trains at build time). *The Dockerfile and Compose file were written but not built in the authoring environment, so test them once locally.*

## Forecasting setup
At the end of day D-1, predict every open hour of day D. Features use only what is known then: calendar, planned roster, a rain *forecast*, and history at least 24 hours old. Actual arrivals, actual absences and actual rain on day D are never used. `tests/test_features.py` proves this by scrambling all data from day D onward and checking that day D's features do not change.

Chronological split: train 2024-01-29 to 2025-06-30, validation to 2025-09-30 (hyper-parameters, alert cutoffs), test Oct-Dec 2025 (scored once after refitting on train+validation).

## Results (test period, synthetic data)
| | Baseline (same hour last week) | Ridge | Gradient boosting |
|---|---|---|---|
| Demand MAE (patients/hour) | 5.29 | 3.84 | **3.46** |
| Wait MAE (minutes) | 12.97 | 10.20 | **9.03** |
| High-wait alert F1 (wait >= 60 min) | 0.15 | **0.43** | 0.36 |

Things the numbers also say:
* Gradient boosting wins on error, but **Ridge is better at the alert task** (F1 0.43 vs 0.36). With 82 high-wait hours in the test set, that gap is small and noisy.
* The 80% bands contain the truth 74% (demand) and 72.5% (wait) of the time, so they are a little **too narrow**.
* The biggest misses are queue "snowballs" (e.g. 29 Dec 2025, the Monday after the Christmas closure, with real waits of 210-240 min against ~60-75 predicted). The simulator's backlog dynamics are nonlinear and the models under-predict extreme days.
* The test window excludes winter, the simulated demand peak.

Full tables, subgroup errors and failure cases: [`reports/evaluation_report.md`](reports/evaluation_report.md).

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /api/meta` | clinics, date range, alert cutoff, evaluation summary, disclaimer |
| `GET /api/forecast?clinic_id=CLN-01&date=2025-12-15&planned_staff=6` | hourly forecast with bands and alert flags; `planned_staff` is optional (what-if) |
| `GET /api/staffing?clinic_id=CLN-01&date=2025-12-15` | predicted worst-hour wait for rosters of 1-12 nurses |

Dates in the training or validation period are flagged `in-sample`. Forecasts reach one day past the latest record. Interactive docs at `/docs`.

## Design decisions worth explaining in an interview
* **Why ML and not rules?** Demand depends on interacting calendar effects (weekday x hour x holiday rebound x month start x season) that are awkward to hand-code; but the baseline is kept so the model must earn its place.
* **Staffing what-if.** The wait model is constrained to be non-increasing in planned staff. In the simulator rosters vary independently of demand, so the effect is identifiable. With real data rosters respond to demand, the effect would be confounded, and the what-if must not be read as causal.
* **Alert cutoffs are tuned on validation, not test.** The upper-bound rule (90% bound >= 60 min) trades precision for recall (0.56 vs 0.33).
* **Monitoring.** `python -m clinicflow.monitoring` computes PSI of recent inputs against the training period. On this data it flags rain as a major shift; that is seasonal (December vs a reference period with dry months), not a fault, which is exactly why a drift flag needs a human to interpret it.

## Known limitations and next steps
* All effects come from the simulator I wrote; accuracy on real clinics is unknown.
* Data is stored in CSV. The roadmap's PostgreSQL storage, MLflow tracking and cloud deployment are not implemented (hyper-parameter trials are logged in `models/artifacts/metadata.json`).
* Next: a pilot with de-identified aggregate counts from a data partner under POPIA governance, queue-theory features for extreme days, conformal calibration of the bands, and holiday data from an official source instead of the hard-coded list.
