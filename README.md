# AgentWeather (Islamabad, Pakistan)

Agentic 24-hour forecasts for AQI, temperature, precipitation (mm + probability), humidity,
UV index and wind (speed + direction). 10Pearls SHINE Cohort 10.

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
