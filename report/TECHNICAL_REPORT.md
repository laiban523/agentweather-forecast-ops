# AgentWeather: Technical Report

Agentic 24-hour weather and air-quality forecasting for **Islamabad, Pakistan** (33.6844 N, 73.0479 E).
10Pearls SHINE Cohort 10, Data Science track.
Repository: https://github.com/laiban523/agentweather-forecast-ops
Live dashboard: [LIVE_DASHBOARD_URL]

All figures below come from the committed artifacts in `data/`, `models/` and `report/`.
Numbers that keep changing while the hourly workflow runs are marked `[UPDATE_ON_JAN_9: ...]` and are
filled in once, after the workflows are disabled, using `python scripts/final_stats.py`.

---

## 1. Data sources and fusion strategy

**Target location and metrics.** One fixed site, Islamabad. Eight stored columns make up the six
metric groups: `aqi`, `temperature_c`, `precipitation_mm`, `rain_probability_pct`, `humidity_pct`,
`uv_index`, `wind_speed`, `wind_direction`. Every metric is forecast 24 hours ahead.

| Source | Role | What it supplies | Key needed |
|---|---|---|---|
| Open-Meteo Forecast API | Primary, live | temperature, humidity, precipitation, rain probability, wind, UV index | none |
| Open-Meteo Historical Forecast API | Primary, history | the same variables for the 365-day backfill | none |
| Open-Meteo Air Quality API | Primary, live and history | US AQI | none |
| OpenWeather free tier (current weather) | Secondary fallback | temperature, humidity, wind, precipitation | free key |
| AQICN | Secondary fallback | AQI | free token |

**One source for live and history.** The mentor ruling was that training history and live inference must
come from the same source so the model never sees a distribution it was not trained on. Open-Meteo serves
both, so the 365-day backfill and every hourly run use the same variables and units. The paid OpenWeather
One Call 3.0 API is deliberately not used; the project is 100% free tier.

**Fusion (self-healing).** Open-Meteo values are always preferred. When a primary value is null or the
request times out, the hour is filled from OpenWeather (weather) or AQICN (AQI), and the source of every
cell is recorded. That record drives the data quality score in section 2.

**Storage.** Hopsworks free tier (project `agentweather_isb_online`) holds the Feature Groups `features`,
`forecast_ledger`, `agent_call_log`, `drift_log` and the Model Registry. A storage wrapper writes a local
Parquet and SQLite mirror on every run and falls back to it, with a circuit breaker, if Hopsworks returns a
quota, rate or connection error.

**Result of the backfill.** 8,738 hourly rows, from 2025-12-29 06:00 UTC to 2026-12-28 07:00 UTC,
with **0 missing hours, 0 duplicate hours, 0 imputed cells and 0 fallback cells**.

---

## 2. Imputation and the Data Quality Score

**Imputation rules** (applied in order):

1. Gaps of up to 3 hours: linear interpolation (wind direction is interpolated through its sin and cos
   components, so 350 degrees to 10 degrees passes through north rather than south).
2. Longer gaps: the value at the same hour on the previous 1 to 7 days.
3. Missing precipitation: 0.0 mm (a dry hour is the common case and a missing reading is not rain).
4. Any remaining cell: a documented default.

**Data Quality Score (differentiator 1).** Every hour gets a score from 0 to 100 equal to 100 times the mean
credit of its eight metrics:

| Cell origin | Credit |
|---|---|
| Primary source | 1.0 |
| Stored value | 0.9 |
| Secondary source (fallback) | 0.8 |
| Interpolated | 0.5 |
| Seasonal (same hour, previous days) | 0.3 |
| Default | 0.2 |

On the backfill the mean and the minimum score are both **100**, because Open-Meteo returned every value.
The score is logged per hour, plotted on the dashboard, and the live window is monitored separately so a
degrading source shows up immediately. Live window so far: mean quality 100, 0 hours below 100.
`[UPDATE_ON_JAN_9: live mean data quality and number of hours below 100, from final_stats.py]`

---

## 3. Exploratory data analysis

Full figures are in `report/figures/eda/` (daily series, distributions, IQR outliers, diurnal and
seasonal cycles, correlations, autocorrelation, missingness) and on the dashboard's EDA tab.

| Metric | Mean | Std | Skew | IQR outliers | Peak hour (UTC) | Note |
|---|---|---|---|---|---|---|
| AQI | 115.2 | 31.3 | 0.33 | 0 rows | 13 | range 58 to 210, ADF p = 5e-7 (stationary) |
| Temperature (°C) | 21.9 | 7.9 | -0.14 | 0 | 9 | strong seasonal cycle, ADF p = 0.18 (not stationary) |
| Precipitation (mm) | 0.106 | 0.53 | 8.6 | **1,096 rows (12.5%)** | 22 | 87.5% of hours are dry |
| Rain probability (%) | 17.7 | 28.8 | 1.60 | **1,067 rows (12.2%)** | 9 | median 0, long right tail |
| Humidity (%) | 61.9 | 19.6 | -0.30 | 0 | 1 | |
| UV index | 1.71 | 2.48 | 1.31 | **359 rows (4.1%)**, fences -4.575 / 7.625 | 8 | |
| Wind speed (m/s) | 1.70 | 0.99 | 1.12 | 2.0% | 9 | |
| Wind direction (°) | 194.1 (naive) | 120.4 | | none | 22 | circular, see below |

**Outliers.** The IQR rule flags 12.5% of precipitation and 12.2% of rain probability rows and 4.1% of UV
rows. These are not errors. Rain is an intermittent process (87.5% dry hours), so a monsoon hour is
statistically an outlier and is also exactly the event the system must forecast. UV flagged rows are the
high-sun midday hours of summer. **No outlier was removed or clipped.** Deleting them would have taught the
models that heavy rain and extreme UV never happen, and the Alert Agent would never see them.

**Circular wind direction.** An arithmetic mean of angles is meaningless (the mean of 350 and 10 degrees is
180, not 0). The arithmetic mean above (194°) is shown only to make that point. The circular mean is
**354.6°** with a resultant length of **0.329**, so the wind direction is only weakly concentrated. The
models receive `sin` and `cos`, and errors are measured as circular differences.

**Relationships.** Strongest correlations: UV vs the cosine of wind direction -0.61, temperature vs UV
+0.54, humidity vs UV -0.52, temperature vs humidity -0.46. Temperature and humidity move in opposite
directions through the day, which is physically expected.

**Non-stationarity.** Temperature is not stationary (ADF p = 0.18) because of the annual cycle. This is why
the feature set includes day-of-year sin and cos in addition to the cyclic hour encoding, and why drift
detection is expected to fire in winter (section 6).

---

## 4. Model choices, validation design and results

### 4.1 Features and split (anti-leakage)

* 85 features per row: current values, lags (1, 3 and 24 h), rolling means and standard deviations over
  6 and 24 hours, cyclic `hour` and `day of year` (sin and cos), wind direction as sin and cos.
* Each target is shifted 24 hours ahead. The newest 24 rows have no target yet and are held out as the live
  forecasting rows.
* **Chronological split, never shuffled.** Validation is the newest **28 days (672 rows)**, preceded by a
  **24-hour embargo** so a training target cannot overlap a validation feature window.
  Train 2025-12-29 06:00 to 2026-11-28 09:00 UTC (8,020 rows). Validation 2026-11-29 10:00 to
  2026-12-27 09:00 UTC (672 rows). 24 live rows.
* Scalers (for the MLP) are fit on the training rows only.

### 4.2 Three model families per metric

| Family | Model | Why |
|---|---|---|
| Statistical | SARIMAX (with exogenous regressors, causal) | classical time-series baseline with seasonality |
| Classical ML | Random Forest | handles non-linear interactions, little tuning, gives SHAP TreeExplainer |
| Deep learning | PyTorch multi-layer MLP | learns non-linear lag interactions, CPU-friendly |

All three are compared with the **24-hour naive persistence baseline** (the value now is the forecast for
24 hours from now) using RMSE, MAE and R².

### 4.3 Validation results (28 days, RMSE, lower is better)

| Metric | Naive | SARIMAX | Random Forest | PyTorch MLP | Best | Gain vs naive |
|---|---|---|---|---|---|---|
| AQI | 27.19 | 24.59 | **22.84** | 23.46 | RF | 16.0% |
| Temperature (°C) | 1.649 | 2.139 | **1.546** | 1.939 | RF | 6.3% |
| Precipitation (mm) | 0.692 | 0.493 | 0.489 | **0.484** | MLP | 30.1% |
| Rain probability (%) | 34.64 | 28.99 | **28.69** | 29.22 | RF | 17.2% |
| Humidity (%) | 12.455 | 12.123 | **10.65** | 10.745 | RF | 14.5% |
| UV index | 0.584 | 0.565 | **0.439** | 0.470 | RF | 24.8% |
| Wind speed (m/s) | 1.031 | 0.847 | **0.748** | 0.800 | RF | 27.5% |
| Wind direction (°) | 66.38 | 62.89 | 63.85 | **60.70** | MLP | 8.6% |

Validation R² (RF / MLP): AQI 0.16 / 0.11, temperature **0.76** / 0.63, precipitation -0.02 / 0.00,
rain probability 0.02 / -0.02, humidity 0.40 / 0.39, UV **0.84** / 0.82, wind speed 0.22 / 0.11,
wind direction -0.04 / 0.06.

### 4.4 Honest discussion

* **SARIMAX is worse than naive on temperature**: RMSE 2.139 against 1.649 (**29.7% worse**). Persistence is
  already strong for temperature because the daily cycle makes "same time yesterday" a good forecast
  (naive R² = 0.73), and a SARIMAX fitted to a year of data with an annual seasonal structure over-smooths the
  daily cycle in a winter validation window. It is kept in the benchmark and not promoted.
* **Precipitation, rain probability and wind direction have R² close to zero for every model.** The models beat
  naive only because naive is very poor here (naive R² of -1.05 for precipitation, a one-day-old rain event is
  a bad forecast of the next day), not because they predict rain well. A 24-hour-ahead hourly rain amount
  cannot be predicted well from single-site history; the honest reading is that these three forecasts carry
  little skill beyond the climatological mean. The Alert Agent therefore treats rain amount and wind
  direction as supporting information, and wind direction alone never triggers an alert.
* **AQI skill is modest** (R² 0.16 at best). Air quality in Islamabad depends on emissions and regional
  transport events that single-site lags only partly capture.
* **Temperature and UV are well predicted** (R² 0.76 and 0.84), as expected for strongly cyclic variables.
* **Metric choice for the winner.** In the latest benchmark run the Random Forest has the lowest RMSE on 6 of 8 metrics and the MLP on 2 of 8 (precipitation, wind direction). SARIMAX wins none. The registry champion for AQI is still the MLP v1 (22.679), registered in an earlier run on a window two hours older, where it was marginally ahead of the Random Forest.

### 4.5 Champion-challenger registry

A challenger is registered as a new version but promoted to champion **only if its validation RMSE is lower
than both the naive baseline and the current champion, re-scored on the same window.**

Current champions: AQI MLP v1 (22.679), temperature RF v1 (1.538), precipitation MLP **v2** (0.484),
rain probability RF **v2** (28.692), humidity RF **v2** (10.650), UV RF **v2** (0.439), wind speed RF v1
(0.742), wind direction MLP **v2** (60.699).

Five metrics promoted a v2 in the first daily training run. These promotions are **marginal** (for example
humidity: MLP v1 10.6595 to RF v2 10.6503). Most of the gain comes from the training window shifting by two
hours between the first and second training runs (`train_end` moved from 07:00 to 09:00 UTC), not from a
better model. This is an honest limitation of a champion-challenger rule that compares models on a window that
moves with the data. A fixed promotion margin of 1e-6 RMSE guards against floating-point ties only.

`[UPDATE_ON_JAN_9: final promotion summary, which metrics reached v3 or higher, and the final champion table]`

---

## 5. Explainability (SHAP and LIME)

Per metric, the champion model is explained globally (SHAP mean absolute values over 150 validation rows,
85 features) and locally for the live forecast row (SHAP and LIME). Random Forest champions use the exact
`TreeExplainer`; MLP champions use `KernelExplainer`. Figures are in `report/figures/explainability/` and on
the dashboard.

| Metric | Champion | Top SHAP features | Reading |
|---|---|---|---|
| AQI | MLP | aqi (5.07), aqi_lag_1h (4.45), aqi_roll_mean_6h (3.02), doy_cos (2.03), aqi_lag_24h (2.01) | persistence plus a seasonal term |
| Temperature | RF | temperature_c (5.59), lag_1h (2.53), lag_24h (1.19), roll_mean_6h (0.72) | lagged temperature dominates |
| Precipitation | MLP | rain_probability_pct (0.0079), wind_dir_cos_roll_std_24h (0.0066), wind_dir_cos_roll_std_6h (0.0055) | tiny attributions: little signal |
| Rain probability | RF | rain_probability_pct (4.59), temperature_c_roll_std_24h (1.91), uv_index_roll_mean_24h (1.34) | cloudiness proxies (UV, temperature variability) |
| Humidity | RF | humidity_pct (5.96), lag_1h (2.39), lag_24h (1.19), uv_index_lag_1h (0.85) | UV lowers humidity, as in the correlations |
| UV index | RF | uv_index (0.71), uv_index_lag_24h (0.50), lag_1h (0.17), hour_sin (0.10) | same hour yesterday matters; hour gives the daily curve |
| Wind speed | RF | doy_sin (0.093), wind_speed (0.080), humidity_roll_mean_6h (0.070) | seasonal phase leads; weak overall |
| Wind direction | MLP | hour_sin (0.021), temperature_c_roll_mean_24h (0.020), doy_cos (0.019) | diurnal and seasonal terms; no dominant feature |

**Insights.** For AQI, temperature, humidity and UV the model is essentially "persistence plus a correction":
the metric's own current value and lags dominate. For precipitation and wind direction the SHAP values are
very small and spread across many weak features, which is consistent with their near-zero R²: the explanation
confirms the benchmark rather than contradicting it. For the live row, SHAP and LIME name the same leading feature for AQI, temperature and rain probability; for humidity, UV, precipitation, wind speed and wind direction they pick different leading features, which is normal for low-signal targets and a reminder that local explanations on one row are noisy.

---

## 6. Agentic architecture, safety rules and performance

### 6.1 LangGraph workflow

A shared-state `StateGraph` runs four nodes in order:
**Forecast Agent** (loads each champion from the registry, or naive persistence if none exists, writes the
`forecast_ledger`) then **Alert Agent** (rules, Groq draft, audit) then **Drift Agent** (PSI, KS and rolling
error) then **Weather Report Agent** (news-style bulletin). A crashing node is recorded and the others still
run.

### 6.2 Safety design: rules decide, the LLM only phrases

* **Hazard detection is deterministic** (`rules.py`), never the LLM. Thresholds: AQI 101 / 151 / 201; heat
  index 32 / 39.4 / 51 °C; cold 5 / 0 / -5 °C; rain 2.5 / 7.6 / 25 mm/h and rain probability of at least 70%;
  humidity high 90 / 95 and low 25 / 15%; UV 6 / 8 / 11; wind 10.8 / 17.2 / 24.5 m/s. Severities are
  advisory, warning, severe.
* **Groq** (`openai/gpt-oss-120b` drafts, `openai/gpt-oss-20b` judges) is called with 3 attempts and logged
  statuses. If it fails for any reason, a hard-coded plain-text template is published and the failure is
  logged. The Llama 3.x models originally planned were retired by Groq, so the project moved to gpt-oss.
* An alert keeps its wording until the hazard signature changes, so Groq is not called every hour.

### 6.3 LLM-as-a-Judge alert auditor (differentiator 2)

Every Groq alert passes two checks before publication:

1. **Deterministic grounding audit.** Every number in the text must match the forecast (rounded as
   displayed) or a threshold; clock times, dates and mask codes are ignored. Since the weekday check was added,
   every named weekday must also be the forecast's weekday (UTC or Pakistan time).
2. **LLM judge** scores faithfulness and tone.

`alert_quality_score` = 55 grounding + 20 hazard coverage + 10 audience coverage + 15 LLM judge. **Any
invented number caps the score at 60 and the draft is replaced by the template.** Pass mark: 80.

### 6.4 Performance of the agents

| Quantity | Value |
|---|---|
| First live alert (AQI about 143, advisory) | `alert_quality_score` 96.7 (grounding 100, LLM judge 78) |
| First run Groq calls | 4 calls, 4 success, latencies 622 / 207 / 516 / 390 ms |
| First-run drift log | 10 rows: 7 flagged data-drift events, 3 baseline rows |
| Model drift | skipped until 24 forecasts have matured against actuals (0 of 24 at first run) |
| Retraining triggered by drift | 0 |

Multi-day live statistics:

* Total live hourly forecast runs: `[UPDATE_ON_JAN_9: hourly_forecast_runs]`
* Total alerts fired: `[UPDATE_ON_JAN_9: alerts_fired, split Groq vs template]`
* Average `alert_quality_score`: `[UPDATE_ON_JAN_9: alert_quality_mean, min, n]`
* Drift events: `[UPDATE_ON_JAN_9: drift_events, split data vs model, by metric]`
* Retrains triggered by drift: `[UPDATE_ON_JAN_9: retrains_triggered]`
* Groq call failure / template fallback rate: `[UPDATE_ON_JAN_9: llm_failure_rate_pct, llm_failed of llm_calls, mean and p95 latency]`
* Live forecast skill against actuals (RMSE vs naive on matured forecasts): `[UPDATE_ON_JAN_9: live_skill table]`

### 6.5 Drift detection

* **Data drift:** Population Stability Index (flag at 0.25, severe at 1.0) and a two-sample KS test, comparing
  a 28-day reference window with the most recent 14 days, per metric.
* **Model drift:** rolling RMSE of matured forecasts above 1.5 times the champion's validation RMSE, which needs
  at least 24 matured forecasts.
* **Retrain rule:** only model drift, or severe data drift in at least five metrics, triggers retraining, with a
  6-hour cooldown. Seven data-drift flags appeared in the very first run (AQI PSI 1.99, temperature PSI 1.34 and
  KS 0.396, rain probability PSI 0.31, humidity PSI 0.28, wind speed PSI 0.287). That is expected: the
  reference window is late autumn and the current window is mid-winter, so temperature, AQI and humidity genuinely shift.
  An early version retrained on every such flag; the rule above fixed that loop.

### 6.6 What-If Hazard Simulator (differentiator 3)

The dashboard lets an evaluator set AQI, temperature, rain probability, UV and wind speed (and, under
"More inputs", rain amount, humidity and wind direction) or pick a preset (smog episode, heatwave, cold
snap, cloudburst, storm winds). Pressing Run sends that forecast through the **real LangGraph workflow with
`dry_run=True`**: Groq drafts, the judge audits, the report is written, and nothing is written to the
production ledger, call log, drift log, outputs file or history. The page proves this by comparing a SHA-256
fingerprint of the production files before and after the run, and the test suite asserts it. Session caps
(20 simulator runs, 15 Q&A questions) protect the free Groq quota.

### 6.7 Dashboard

Six tabs: Forecast (cards, charts, data quality, champion versions), Broadcast (news bulletin and three
audience advisories), What-if simulator, Agent activity (alerts, judge scores, drift, LLM call log, live
skill), EDA and models (figures, benchmark table, SHAP and LIME), and Ask the forecast (a Groq chatbot
grounded in the forecast, ledger and EDA summary; its answer is accepted only if every number and weekday
passes the same grounding check, otherwise a rule-based answer is shown).

---

## 7. Issues encountered and engineering fixes

| # | Issue | Fix |
|---|---|---|
| 1 | **OpenWeather returned 401** for several hours after key creation (new keys take time to activate). | The ingestion treats a 401 as a source outage, falls back to Open-Meteo values, logs the fallback in the quality score, and recovers automatically once the key becomes active. |
| 2 | **Hopsworks quota and read errors** (a 404 on the first read before the remote groups exist; free-tier limits). | Storage wrapper with a circuit breaker: local Parquet/SQLite is always written, Hopsworks is synced every 6 hours, and any Hopsworks failure degrades to local without failing the run. |
| 3 | **GitHub Actions runners are ephemeral**, so local files vanish between runs. | Each workflow commits `data/`, `report/` and model metadata back to the repository, which is also what the dashboard reads. |
| 4 | **Promotion tie from floating-point noise**: an identical model could "improve" by 1e-12 and be promoted. | `PROMOTION_MARGIN = 1e-6`; promotion requires a strictly lower RMSE beyond the margin. |
| 5 | **SARIMAX leakage**: an early version used future exogenous values. | Made causal: exogenous inputs are lagged to information available at forecast time. |
| 6 | **Circular wind direction** mishandled by ordinary averaging and errors. | sin/cos encoding, circular mean, and circular error for RMSE and drift. |
| 7 | **Groq models retired** (Llama 3.x ids returned errors). | Moved to `openai/gpt-oss-120b` (draft) and `openai/gpt-oss-20b` (judge); failures fall back to templates and are logged. |
| 8 | **Retrain loop**: drift flagged on every hourly run because the reference window straddled a season change. | 14-day current window, retrain only on model drift or severe drift in at least five metrics, daily de-duplication and a 6-hour cooldown. |
| 9 | **LLM hallucination risk.** | Number-grounding auditor with a cap of 60 on any invented number; template replaces the draft. |
| 10 | **Weekday hallucination found in live data.** The daily report said "Friday" for a forecast valid on Tuesday 29 December; the number-only audit could not see it. | The prompt now carries the forecast weekday (UTC and PKT), the writers are told not to invent days, and the auditor rejects any weekday that is not the forecast's. Covered by new tests. |
| 11 | **Git push rejected (GH007)** because the commit email was private. | Commits use the GitHub no-reply address. |
| 12 | **Dashboard must be cheap and robust**: no PyTorch on Streamlit Cloud, no hanging on Hopsworks. | `requirements.txt` carries no torch or hopsworks; the optional live Hopsworks read runs in a worker thread with a hard timeout; all loaders return empty frames on missing files; the app is tested against an empty repository and a populated one. |

### Limitations and next steps

* One city and about one year of history: seasonal behaviour is learned from a single cycle.
* Rain amount, rain probability and wind direction forecasts have almost no skill beyond climatology (R² near
  zero); the system reports them but does not rely on them for alerts.
* Champion promotions are marginal when the validation window moves with the data; a fixed holdout would make
  promotions more meaningful.
* Live forecast skill against actuals needs several days of matured forecasts before it is informative.
* With more time: quantile forecasts for uncertainty bands, probabilistic rain models, and multi-year history.

`[UPDATE_ON_JAN_9: one sentence summarising live behaviour over the run: uptime of hourly workflow, any
source outages seen, any template fallbacks]`
