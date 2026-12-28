# AgentWeather (Islamabad, Pakistan)

[![Hourly pipeline](https://github.com/laiban523/agentweather-forecast-ops/actions/workflows/hourly_pipeline.yml/badge.svg)](https://github.com/laiban523/agentweather-forecast-ops/actions/workflows/hourly_pipeline.yml)
[![Training pipeline](https://github.com/laiban523/agentweather-forecast-ops/actions/workflows/training_pipeline.yml/badge.svg)](https://github.com/laiban523/agentweather-forecast-ops/actions/workflows/training_pipeline.yml)

Agentic 24-hour forecasts for AQI, temperature, precipitation (mm + probability), humidity,
UV index and wind (speed + direction). 10Pearls SHINE Cohort 10.
Technical report: [report/TECHNICAL_REPORT.md](report/TECHNICAL_REPORT.md)

## Architecture

```
Open-Meteo (weather, UV, air quality) ──┐
OpenWeather free / AQICN (fallbacks) ───┴─> ingestion + imputation + data_quality_score
                                                  │
                         Hopsworks Feature Store ◄┴► local Parquet/SQLite mirror
                                                  │
        training (daily, GitHub Actions): SARIMAX | Random Forest | PyTorch MLP  vs  24h naive baseline
                                                  │ promote only if validation RMSE improves
                                         Model Registry (champion per metric)
                                                  │
 hourly (GitHub Actions): LangGraph  Forecast Agent -> Alert Agent -> Drift Agent -> Weather Report Agent
        rules decide hazards | Groq drafts the text | LLM-as-a-Judge audits it | template fallback
                                                  │ results committed to data/
                                         Streamlit dashboard (reads data/ and report/)
```

* **Hourly workflow** ingests the newest hour, forecasts the next 24 h, runs the four agents and commits the results.
* **Training workflow** retrains daily and on drift, and promotes a challenger only if its validation RMSE is lower.
* **Triggers.** Both workflows run on a GitHub Actions `schedule` and can also be started with `workflow_dispatch`.
  GitHub's free scheduler is best effort and can delay or skip runs, so an external cron service (cron-job.org)
  also calls the workflow-dispatch API every hour at minute 25 and daily at 05:40 PKT. GitHub labels those runs
  "Manually run" because it labels every API-triggered run that way. A shared concurrency group queues
  overlapping runs so only one writes to the repo at a time.
* **Dashboard** (`src/dashboard/app.py`) shows the forecast, the news-style broadcast, the what-if hazard simulator,
  agent activity and MLOps panels, EDA, benchmarks, SHAP and LIME, and a grounded forecast Q&A.

## Run the dashboard

```bash
uv sync --extra ml --extra agents --extra dashboard --group dev
uv run streamlit run src/dashboard/app.py
```
Put `GROQ_API_KEY` in `.env` to let the simulator and the Q&A call Groq live. Without it they use the
deterministic template fallback. On Streamlit Community Cloud use `requirements.txt` and add the key under
Settings > Secrets (`GROQ_API_KEY = "..."`).



**Phase 1:** repo scaffold, unified storage with Hopsworks fallback, hourly
ingestion / backfill, imputation, data-quality score, leakage-free features, tests.

**Phase 2:** EDA, three model families per metric (SARIMAX, Random Forest, PyTorch MLP), a
champion-challenger Model Registry and SHAP/LIME explainability.

## Quick start
```bash
uv sync --group dev                 # or: pip install -e . pytest
cp .env.example .env                # fill in keys (Open-Meteo needs none)
uv run pytest                       # offline tests
uv run python -m src.ingestion.ingest --mode backfill --days 365
uv run python -m src.ingestion.ingest --mode hourly
uv run python -m src.ingestion.ingest --mode sync     # push local backlog to Hopsworks
```
Add `--local-only` to skip Hopsworks, `--no-secondary` to use Open-Meteo only.

## Data sources
Open-Meteo is primary for live and history (same source, as required): forecast API (live),
Historical Forecast API (history; has UV index and rain probability), Air Quality API (US AQI).
OpenWeather (free) and AQICN are secondary fallbacks that fill missing values.

## Imputation
Gaps <= 3h: linear interpolation (wind direction via sin/cos). Longer gaps: same hour of the
previous 1-7 days. Missing precipitation: 0.0. `data_quality_score` = 100 x mean credit over the
8 metrics (primary 1.0, stored 0.9, secondary 0.8, interpolated 0.5, seasonal 0.3, default 0.2).

## Storage
Hopsworks Feature Groups `features`, `forecast_ledger`, `agent_call_log`, `drift_log` + Model
Registry. On quota / rate / connection errors the run continues on local Parquet + SQLite +
`models/`. Local is always written as a mirror.

## Phase 2: EDA, models, registry, explainability
```bash
uv sync --extra ml --group dev
uv run python -m src.training.eda            # report/figures/eda/*.png + report/eda_summary.json
uv run python -m src.training.train          # report/model_benchmarks.csv/.json, registry promotion
uv run python -m src.training.explain        # report/figures/explainability/*.png + explainability.json
uv run pytest
```
Validation is the newest 28 days with a 24h embargo before it (no shuffling, scalers fit on the
training rows only). Every metric gets one SARIMAX, one Random Forest and one PyTorch MLP,
scored by RMSE / MAE / R2 against the 24h persistence baseline. A challenger is promoted only if
its validation RMSE is lower than both the baseline and the current champion (re-scored on the
same window). Wind direction is modelled as sin/cos and rebuilt into degrees with circular errors.
Use `--local-only` on any command to skip Hopsworks.

## Phase 3: agents (LangGraph + Groq)
```bash
uv sync --extra ml --extra agents --group dev
uv run python -m src.agents.run_agents --mode hourly
```
Hazards come from deterministic rules for all metric groups. Groq (`openai/gpt-oss-120b` drafts,
`openai/gpt-oss-20b` judges) only phrases the advisory. Every number and weekday in the text is checked
against the forecast; any invented number caps the quality score at 60 and the template is published.
Drift uses PSI and KS (data) and rolling error against validation RMSE (model); retraining is triggered
only by model drift or severe data drift in at least five metrics.

## Phase 4: dashboard, deployment and report
`src/dashboard/` holds the Streamlit app, data layer, what-if simulator (runs the real graph with
`dry_run=True`, nothing is written to production logs) and the Q&A helper. `scripts/final_stats.py` prints
the final live statistics from `data/` for the report.
