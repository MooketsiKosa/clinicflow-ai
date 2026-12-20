# ClinicFlow AI - model evaluation report

> **All data is synthetic.** Results describe how well models recover patterns that were
> *built into the simulator*. They are not evidence of real-world accuracy, and nothing here
> shows that the tool reduces waiting times.

## 1. Dataset
* Source: `clinicflow.ingestion.synthetic` (seed 42); licence: generated, no third-party data.
* Three fictional clinics, hourly records, 2026-01-01 to 2026-12-31; clinics open Mon-Fri 07:00-15:59, closed on public holidays.
* Rows used for modelling (open hours after a 28-day lag warm-up): train 3,429, validation 1,107, test 1,728.
* Raw file SHA-256: `ca5b60a10bf2d917fbf79e7b3ff47515afe6724c195d1c4a79bbf979b3212281`
* Limitations: simulator effects (weekday, winter peak, month-start, post-holiday rebound, rain) are assumptions; no real patient mix, no walk-outs beyond a 240-minute cap, no appointment system.

## 2. Task and split
Forecast, 24 hours ahead, hourly arrivals and average waiting time for each open hour. Features use only information available
at the end of the previous day (calendar, planned roster, rain forecast, lagged history >= 24 h). Chronological split:
train 2026-01-29 to 2026-07-31; validation 2026-08-01 to 2026-09-30 (hyper-parameters and alert cutoffs);
test 2026-10-01 to 2026-12-31 (scored once, after refitting on train+validation).
The test window is Oct-Dec only, so it does **not** cover the winter demand peak.

## 3. Models
Baseline: same clinic and hour one week earlier (fallbacks: 3-week same-weekday mean, then training mean).
Alternative: Ridge regression. Final: histogram gradient boosting (hyper-parameters chosen on validation:
demand `{'learning_rate': 0.05, 'max_depth': 4, 'max_iter': 300}`, wait `{'learning_rate': 0.05, 'max_depth': 4, 'max_iter': 300}`), plus 10%/90% quantile models
for an 80% band. The wait model is constrained so that more planned staff can never increase predicted wait.

## 4. Demand forecast (test)
| Method | n | mae | rmse | bias |
|---|---|---|---|---|
| Seasonal naive (baseline) | 1728 | 5.10 | 7.01 | -0.31 |
| Ridge regression | 1728 | 3.95 | 5.10 | 1.32 |
| Gradient boosting (final) | 1728 | 3.56 | 4.77 | -0.20 |

80% interval coverage (target about 0.80): **0.710**

## 5. Waiting-time forecast (test)
| Method | n | mae | rmse | bias |
|---|---|---|---|---|
| Seasonal naive (baseline) | 1722 | 15.24 | 26.56 | -0.26 |
| Ridge regression | 1722 | 14.62 | 19.85 | 6.91 |
| Gradient boosting (final) | 1722 | 12.20 | 18.35 | 1.36 |

80% interval coverage (target about 0.80): **0.744**

## 6. High-wait alerts (actual wait >= 60 min; test prevalence 7.0%)
Cutoffs were tuned on validation data and applied unchanged to test. A false alarm costs a manager a
roster check; a missed alert means an unprepared clinic, so recall matters - the upper-bound rule trades precision for recall.

| Method | cutoff (min) | precision | recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Seasonal naive (baseline) | 40.00 | 0.14 | 0.28 | 0.18 | 34 | 214 | 86 |
| Ridge regression | 45.00 | 0.24 | 0.97 | 0.39 | 116 | 360 | 4 |
| Gradient boosting (final) | 60.00 | 0.44 | 0.43 | 0.44 | 52 | 66 | 68 |
| Gradient boosting upper-bound rule | 60.00 | 0.21 | 0.80 | 0.33 | 96 | 359 | 24 |

## 7. Error analysis
Demand MAE by clinic (patients/hour):

| clinic_id | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| CLN-01 | 576 | 7.02 | 5.27 | 4.93 |
| CLN-02 | 576 | 5.12 | 3.63 | 3.50 |
| CLN-03 | 576 | 3.15 | 2.96 | 2.25 |

Waiting-time MAE by clinic (minutes):

| clinic_id | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| CLN-01 | 576 | 14.06 | 14.95 | 10.52 |
| CLN-02 | 576 | 17.66 | 16.21 | 14.21 |
| CLN-03 | 570 | 13.99 | 12.67 | 11.86 |

Demand MAE after a public holiday vs other days:

| day_after_holiday | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| no | 1674 | 5.11 | 3.89 | 3.56 |
| yes | 54 | 4.61 | 5.86 | 3.56 |

Waiting-time MAE by hour of day (minutes):

| hour | n | Baseline | Ridge | GBM |
|---|---|---|---|---|
| 7 | 192 | 8.43 | 13.40 | 9.06 |
| 8 | 192 | 12.02 | 11.54 | 10.09 |
| 9 | 192 | 19.64 | 13.16 | 11.97 |
| 10 | 192 | 20.64 | 14.92 | 12.88 |
| 11 | 192 | 20.19 | 16.82 | 13.81 |
| 12 | 192 | 16.28 | 16.11 | 13.06 |
| 13 | 192 | 15.51 | 15.68 | 12.79 |
| 14 | 191 | 13.43 | 15.19 | 13.58 |
| 15 | 187 | 10.92 | 14.72 | 12.54 |

Largest waiting-time errors on test:

| timestamp | clinic_id | planned_staff | arrivals | pred_demand | avg_wait_minutes | pred_wait |
|---|---|---|---|---|---|---|
| 2026-12-14 14:00:00 | CLN-02 | 4 | 5 | 12.1 | 10.3 | 118.4 |
| 2026-11-16 15:00:00 | CLN-02 | 4 | 4 | 9.7 | 18.0 | 124.9 |
| 2026-12-14 12:00:00 | CLN-02 | 4 | 16 | 14.1 | 27.9 | 129.6 |
| 2026-12-14 13:00:00 | CLN-02 | 4 | 13 | 12.9 | 28.6 | 125.3 |
| 2026-12-14 11:00:00 | CLN-02 | 4 | 15 | 16.5 | 41.9 | 137.0 |
| 2026-12-14 15:00:00 | CLN-02 | 4 | 10 | 8.0 | 21.8 | 116.0 |
| 2026-10-19 14:00:00 | CLN-02 | 4 | 14 | 13.6 | 205.0 | 116.9 |
| 2026-10-19 13:00:00 | CLN-02 | 4 | 19 | 13.7 | 204.4 | 118.5 |

Figures: `reports/figures/forecast_vs_actual_week.png`, `reports/figures/residuals.png`.

## 8. Reproducibility
Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5,
numpy 2.5.3. Run `python -m clinicflow.pipeline` to regenerate data, models and this report.

## 9. Intended and prohibited use
Intended: classroom/portfolio demonstration of operational forecasting for clinic planning with synthetic data.
Prohibited: triage, diagnosis, treatment decisions, individual patient prioritisation, or any claim of real impact without a
properly evaluated pilot using de-identified data under appropriate governance (POPIA).
