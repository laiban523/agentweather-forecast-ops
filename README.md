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

## Phase 3: agents and automation
```bash
uv sync --extra ml --extra agents --group dev
uv run python -m src.agents.run_agents --mode hourly --dry-run   # runs everything, writes nothing
uv run python -m src.agents.run_agents --mode hourly             # Forecast -> Alert -> Drift (+ Report on a new alert)
uv run python -m src.agents.run_agents --mode daily              # same, and always writes the weather report
uv run pytest
```
A LangGraph `StateGraph` with one shared state runs four agents in order:
**Forecast** (loads each metric's champion from the Model Registry, falls back to 24h persistence,
writes `forecast_ledger`) -> **Alert** (deterministic hazard rules in `src/agents/rules.py`; Groq
only phrases the advisory for the public, sensitive groups and outdoor workers) -> **Drift** (data
drift with PSI/KS, model drift from the rolling error in the ledger, sets `retrain_triggered`) ->
**Weather Report** (daily, and immediately when a new alert fires).

Safety never depends on the LLM: hazards come from fixed thresholds, and if Groq fails (timeout,
rate limit, 5xx, empty or malformed reply, missing key) the hard-coded plain-text templates are
published. Every Groq attempt is stored in `agent_call_log` (prompt, response, latency, status,
error). Every alert is audited by an LLM-as-a-Judge: numbers must match the forecast or the rule
thresholds (checked in code), all hazards and all three audiences must be covered, and a small
model scores clarity. The result is stored as `alert_quality_score` (0-100). An alert that fails the
audit is replaced by the template.

| Step | Setting |
|---|---|
| Drafting model | `openai/gpt-oss-120b` (`GROQ_DRAFT_MODEL`) |
| Judge model | `openai/gpt-oss-20b` (`GROQ_JUDGE_MODEL`) |
| Retries | 3 attempts per call (timeouts, 429, 5xx, connection errors) |
| Data drift | PSI >= 0.25 or KS p < 0.01 with D >= 0.30; 14-day window vs the 28 days before it |
| Retrain trigger | any model drift (rolling RMSE > 1.5 x validation RMSE) or PSI >= 1.0 in 5+ metrics |

`dry_run=True` runs every agent and every LLM call but writes nothing (no ledger, call log, drift
log or output files); the dashboard's what-if simulator uses it. Latest outputs for the dashboard
are in `data/agent_outputs.json`, and alert/report history in `data/agent_history.jsonl`.

### GitHub Actions
- `hourly_pipeline.yml` (`0 * * * *`): ingest, run agents, commit `data/` and `models/` to `main`
  (`git pull --rebase`, retried push). Every 6th hour the local backlog is synced to Hopsworks.
  If the Drift Agent sets `retrain_triggered`, it starts `training_pipeline.yml`.
- `training_pipeline.yml` (`0 0 * * *`): train, benchmark and register models, SHAP/LIME,
  daily report, commit.

Repository secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT_NAME`, `HOPSWORKS_HOST`,
`OPENWEATHER_API_KEY`, `AQICN_API_KEY`, `GROQ_API_KEY`.
