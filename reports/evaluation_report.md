# ClinicFlow AI - model evaluation report

> **All data is synthetic.** Results describe how well models recover patterns that were
> *built into the simulator*. They are not evidence of real-world accuracy, and nothing here
> shows that the tool reduces waiting times.

## 1. Dataset
* Source: `clinicflow.ingestion.synthetic` (seed 42); licence: generated, no third-party data.
* Three fictional clinics, hourly records, 2024-01-01 to 2025-12-31; clinics open Mon-Fri 07:00-15:59, closed on public holidays.
* Rows used for modelling (open hours after a 28-day lag warm-up): train 9,531, validation 1,755, test 1,701.
* Raw file SHA-256: `64dd70bd5a4ac805ceba2f17e39ce52d32cab4a194853ff508657de4fa91bce1`
* Limitations: simulator effects (weekday, winter peak, month-start, post-holiday rebound, rain) are assumptions; no real patient mix, no walk-outs beyond a 240-minute cap, no appointment system.

## 2. Task and split
Forecast, 24 hours ahead, hourly arrivals and average waiting time for each open hour. Features use only information available
at the end of the previous day (calendar, planned roster, rain forecast, lagged history >= 24 h). Chronological split:
train 2024-01-29 to 2025-06-30; validation 2025-07-01 to 2025-09-30 (hyper-parameters and alert cutoffs);
test 2025-10-01 to 2025-12-31 (scored once, after refitting on train+validation).
The test window is Oct-Dec only, so it does **not** cover the winter demand peak.

## 3. Models
Baseline: same clinic and hour one week earlier (fallbacks: 3-week same-weekday mean, then training mean).
Alternative: Ridge regression. Final: histogram gradient boosting (hyper-parameters chosen on validation:
demand `{'learning_rate': 0.1, 'max_depth': 4, 'max_iter': 200}`, wait `{'learning_rate': 0.05, 'max_depth': 6, 'max_iter': 300}`), plus 10%/90% quantile models
for an 80% band. The wait model is constrained so that more planned staff can never increase predicted wait.

## 4. Demand forecast (test)
| Method | n | mae | rmse | bias |
|---|---|---|---|---|
| Seasonal naive (baseline) | 1701 | 5.29 | 7.44 | -0.27 |
| Ridge regression | 1701 | 3.84 | 5.00 | -0.05 |
| Gradient boosting (final) | 1701 | 3.46 | 4.67 | -0.14 |

80% interval coverage (target about 0.80): **0.740**

## 5. Waiting-time forecast (test)
| Method | n | mae | rmse | bias |
|---|---|---|---|---|
| Seasonal naive (baseline) | 1698 | 12.97 | 23.13 | -0.84 |
| Ridge regression | 1698 | 10.20 | 16.80 | -1.31 |
| Gradient boosting (final) | 1698 | 9.03 | 16.30 | -1.63 |

80% interval coverage (target about 0.80): **0.725**

## 6. High-wait alerts (actual wait >= 60 min; test prevalence 4.8%)
Cutoffs were tuned on validation data and applied unchanged to test. A false alarm costs a manager a
roster check; a missed alert means an unprepared clinic, so recall matters - the upper-bound rule trades precision for recall.

| Method | cutoff (min) | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Seasonal naive (baseline) | 40.00 | 0.10 | 0.27 | 0.15 | 22 | 189 | 60 |
| Ridge regression | 50.00 | 0.44 | 0.43 | 0.43 | 35 | 44 | 47 |
| Gradient boosting (final) | 45.00 | 0.40 | 0.33 | 0.36 | 27 | 41 | 55 |
| Gradient boosting upper-bound rule | 60.00 | 0.31 | 0.56 | 0.40 | 46 | 101 | 36 |

## 7. Error analysis
Demand MAE by clinic (patients/hour):

| clinic_id | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| CLN-01 | 567 | 7.39 | 4.96 | 4.71 |
| CLN-02 | 567 | 5.20 | 3.55 | 3.51 |
| CLN-03 | 567 | 3.28 | 3.00 | 2.15 |

Waiting-time MAE by clinic (minutes):

| clinic_id | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| CLN-01 | 567 | 12.26 | 10.37 | 9.06 |
| CLN-02 | 567 | 14.80 | 11.16 | 10.09 |
| CLN-03 | 564 | 11.85 | 9.07 | 7.93 |

Demand MAE after a public holiday vs other days:

| day_after_holiday | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| no | 1647 | 5.27 | 3.82 | 3.42 |
| yes | 54 | 5.89 | 4.51 | 4.67 |

Waiting-time MAE by hour of day (minutes):

| hour | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| 7 | 189 | 7.93 | 8.33 | 5.35 |
| 8 | 189 | 10.75 | 8.36 | 7.48 |
| 9 | 189 | 15.42 | 10.27 | 10.00 |
| 10 | 189 | 17.21 | 12.03 | 11.62 |
| 11 | 189 | 17.36 | 12.11 | 11.46 |
| 12 | 188 | 15.72 | 11.01 | 9.84 |
| 13 | 189 | 12.84 | 10.52 | 9.60 |
| 14 | 189 | 11.09 | 9.80 | 8.46 |
| 15 | 187 | 8.44 | 9.40 | 7.41 |

Largest waiting-time errors on test:

| timestamp | clinic_id | planned_staff | arrivals | pred_demand | avg_wait_minutes | pred_wait |
|---|---|---|---|---|---|---|
| 2025-12-29 14:00:00 | CLN-02 | 4 | 17 | 12.8 | 240.0 | 60.4 |
| 2025-12-29 15:00:00 | CLN-02 | 4 | 13 | 11.6 | 232.5 | 55.4 |
| 2025-12-29 12:00:00 | CLN-02 | 4 | 19 | 17.2 | 224.5 | 74.6 |
| 2025-12-29 13:00:00 | CLN-02 | 4 | 15 | 15.5 | 210.3 | 70.4 |
| 2025-12-29 11:00:00 | CLN-02 | 4 | 24 | 17.4 | 213.4 | 74.4 |
| 2025-10-27 14:00:00 | CLN-02 | 5 | 22 | 13.6 | 139.4 | 26.8 |
| 2025-10-27 15:00:00 | CLN-02 | 5 | 7 | 9.3 | 124.9 | 15.5 |
| 2025-10-27 13:00:00 | CLN-02 | 5 | 20 | 15.4 | 135.8 | 34.7 |

Figures: `reports/figures/forecast_vs_actual_week.png`, `reports/figures/residuals.png`.

## 8. Reproducibility
Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5,
numpy 2.5.3. Run `python -m clinicflow.pipeline` to regenerate data, models and this report.

## 9. Intended and prohibited use
Intended: classroom/portfolio demonstration of operational forecasting for clinic planning with synthetic data.
Prohibited: triage, diagnosis, treatment decisions, individual patient prioritisation, or any claim of real impact without a
properly evaluated pilot using de-identified data under appropriate governance (POPIA).
