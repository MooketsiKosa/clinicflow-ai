# ClinicFlow AI

![CI](https://github.com/MooketsiKosa/clinicflow-ai/actions/workflows/ci.yml/badge.svg)

Day-ahead forecasts of **patient arrivals** and **average waiting time** for each open hour of a clinic day, with an uncertainty band, high-wait alerts and a "what if we roster more nurses?" view.

> **Synthetic data only.** Three fictional clinics, simulated visits. This is an operational-planning prototype, not a triage or diagnostic tool, and nothing here shows that it reduces real waiting times. See [`model_card.md`](model_card.md).

![ClinicFlow dashboard: expected patients per hour, expected waiting time, likely ranges and a roster stepper](docs/dashboard.png)

## The problem
Busy clinics can build long queues when demand and staffing don't line up, and rosters are set before anyone knows how busy tomorrow will be. A manager needs to know *which hours* are likely to overload the clinic and whether a different roster would help. This project is a decision-support prototype for that question.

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
| Tests (21) incl. a leakage test | `tests/` |
| Docker, Compose, CI | `Dockerfile`, `deployment/`, `.github/workflows/ci.yml` |

## Quick start
**Windows (Command Prompt)**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=src
python -m clinicflow.pipeline
python -m pytest -q
uvicorn api.main:app --reload
```
**macOS / Linux**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
python -m clinicflow.pipeline    # generate data -> validate -> features -> train -> evaluate
python -m pytest -q              # 21 tests
uvicorn api.main:app --reload    # open http://127.0.0.1:8000
```
The pipeline takes about a minute and writes the data, models and `reports/`. Run it before starting the server. Each new terminal needs the environment activated and `PYTHONPATH` set again.

Docker: `docker compose -f deployment/docker-compose.yml up --build` (the image generates data and trains at build time). *The Dockerfile and Compose file have not been built or tested yet.*

## Forecasting setup
At the end of day D-1, predict every open hour of day D. Features use only what is known then: calendar, planned roster, a rain *forecast*, and history at least 24 hours old. Actual arrivals, actual absences and actual rain on day D are never used. `tests/test_features.py` proves this by scrambling all data from day D onward and checking that day D's features do not change.

Chronological split (the whole 2026 calendar year): train 2026-01-29 to 2026-07-31 (the first 28 days are lag warm-up), validation 2026-08-01 to 2026-09-30 (hyper-parameters, alert cutoffs), test 2026-10-01 to 2026-12-31 (scored once after refitting on train+validation).

## Results (test period, synthetic data)
| | Baseline (same hour last week) | Ridge | Gradient boosting |
|---|---|---|---|
| Demand MAE (patients/hour) | 5.10 | 3.95 | **3.56** |
| Wait MAE (minutes) | 15.24 | 14.62 | **12.20** |
| High-wait alert F1 (wait >= 60 min) | 0.18 | 0.39 | **0.44** |

Things the numbers also say:
* One year of data is thin for learning seasonal and holiday effects, and the waiting-time model is the weaker of the two. Ridge is a mixed bag: its alerts catch 97% of long waits but raise three false alarms for every real one (precision 0.24), while gradient boosting is more balanced (precision 0.44, recall 0.43).
* The 80% bands contain the truth 71% (demand) and 74% (wait) of the time, so they are **too narrow**.
* The model leans on last week's wait at the same hour. A one-off queue last week gets carried forward (e.g. 14 Dec 2026, CLN-02: predicted 115-137 min, actual 10-42), and a brand-new queue blow-up is missed (19 Oct 2026, CLN-02: actual about 205 min, predicted about 117).
* The test window (Oct-Dec) excludes the simulated winter demand peak, and December is never seen in training, so the month effect is extrapolated.

Full tables, subgroup errors and failure cases: [`reports/evaluation_report.md`](reports/evaluation_report.md).

## API
| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness |
| `GET /api/meta` | clinics, date range, alert cutoff, evaluation summary, disclaimer |
| `GET /api/forecast?clinic_id=CLN-01&date=2026-12-14&planned_staff=6` | hourly forecast with bands and alert flags; `planned_staff` is optional (what-if) |
| `GET /api/staffing?clinic_id=CLN-01&date=2026-12-14` | predicted worst-hour wait for rosters of 1-12 nurses |

Dates in the training or validation period are flagged `in-sample`. Forecasts reach one day past the latest record. Interactive docs at `/docs`.

## Design decisions worth explaining in an interview
* **Why ML and not rules?** Demand depends on interacting calendar effects (weekday x hour x holiday rebound x month start x season) that are awkward to hand-code; but the baseline is kept so the model must earn its place.
* **Staffing what-if.** The wait model is constrained to be non-increasing in planned staff. In the simulator rosters vary independently of demand, so the effect is identifiable. With real data rosters respond to demand, the effect would be confounded, and the what-if must not be read as causal.
* **Alert cutoffs are tuned on validation, not test.** The upper-bound rule (90% bound >= 60 min) trades precision for recall (recall 0.80 vs 0.43, precision 0.21 vs 0.44).
* **Monitoring.** `python -m clinicflow.monitoring` computes PSI of recent inputs against the training period. On this data it flags rain as a major shift; that is seasonal (December's rainy season against a reference period that includes the dry winter), not a fault, which is exactly why a drift flag needs a human to interpret it.

## Known limitations and next steps
* All effects come from the simulator I wrote; accuracy on real clinics is unknown.
* Data is stored in CSV. PostgreSQL storage, MLflow tracking and cloud deployment are not implemented (hyper-parameter trials are logged in `models/artifacts/metadata.json`).
* Next: a pilot with de-identified aggregate counts from a data partner under POPIA governance, queue-theory features for extreme days, conformal calibration of the bands, and holiday data from an official source instead of the hard-coded list.
