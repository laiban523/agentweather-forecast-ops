"""Read-only data layer of the AgentWeather dashboard.

Everything the Streamlit app shows comes through this module, and nothing in it imports Streamlit,
so it can be unit-tested and reused (the Jan 9 summary script calls ``ops_summary``).

Sources, in order of preference:

1. The artifacts committed by the GitHub Actions workflows: ``data/agent_outputs.json``,
   ``data/agent_history.jsonl``, ``data/agentweather.db`` (forecast_ledger, agent_call_log,
   drift_log), ``data/features.parquet`` and the ``report/`` folder. The deployed app therefore
   updates itself every time a workflow pushes, with no manual edit.
2. Optionally, live Hopsworks tables (``fetch_hopsworks``), read in a worker thread with a hard
   timeout so a frozen free-tier instance can never hang the page.

Every loader returns an empty, correctly-shaped object when a file is missing or unreadable.
Nothing here writes to disk.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src import config

ROOT = Path(__file__).resolve().parents[2]
GO_LIVE = pd.Timestamp("2026-12-28T07:00:00Z")       # first hourly run with the full agent pipeline


# --------------------------------------------------------------------------- locations
@dataclass(frozen=True)
class Paths:
    data: Path = Path(config.DATA_DIR)
    report: Path = ROOT / "report"
    models: Path = Path(config.MODELS_DIR)

    @property
    def outputs(self) -> Path:
        return self.data / "agent_outputs.json"

    @property
    def history(self) -> Path:
        return self.data / "agent_history.jsonl"

    @property
    def db(self) -> Path:
        return self.data / "agentweather.db"

    @property
    def features(self) -> Path:
        return self.data / "features.parquet"

    @property
    def eda_figures(self) -> Path:
        return self.report / "figures" / "eda"

    @property
    def explain_figures(self) -> Path:
        return self.report / "figures" / "explainability"


# --------------------------------------------------------------------------- metric metadata
@dataclass(frozen=True)
class MetricInfo:
    key: str
    label: str
    short: str
    unit: str
    decimals: int


METRIC_INFO = {
    "aqi": MetricInfo("aqi", "Air quality index", "AQI", "AQI", 0),
    "temperature_c": MetricInfo("temperature_c", "Temperature", "Temperature", "°C", 1),
    "precipitation_mm": MetricInfo("precipitation_mm", "Precipitation", "Rain amount", "mm/h", 2),
    "rain_probability_pct": MetricInfo("rain_probability_pct", "Rain probability", "Rain chance", "%", 0),
    "humidity_pct": MetricInfo("humidity_pct", "Humidity", "Humidity", "%", 0),
    "uv_index": MetricInfo("uv_index", "UV index", "UV index", "", 1),
    "wind_speed": MetricInfo("wind_speed", "Wind speed", "Wind speed", "m/s", 1),
    "wind_direction": MetricInfo("wind_direction", "Wind direction", "Wind direction", "°", 0),
}
METRICS = list(config.RAW_METRICS)
FAMILY_LABEL = {
    "statistical_sarimax": "SARIMAX",
    "classical_random_forest": "Random Forest",
    "deep_pytorch_mlp": "PyTorch MLP",
    "naive_persistence_24h": "24h naive baseline",
    "naive_persistence": "24h naive baseline",
}
SEVERITY_COLOR = {"advisory": "#d28e05", "warning": "#e76624", "severe": "#e5484d"}
SEVERITY_RANK = {"advisory": 1, "warning": 2, "severe": 3}

_AQI_BANDS = (
    (50, "Good", "#0aac23"),
    (100, "Moderate", "#d28e05"),
    (150, "Unhealthy for sensitive groups", "#e76624"),
    (200, "Unhealthy", "#e5484d"),
    (300, "Very unhealthy", "#9887ef"),
    (10_000, "Hazardous", "#a3173f"),
)
_COMPASS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def aqi_category(value: float) -> tuple:
    """(label, colour) of a US EPA AQI value."""
    if value is None or not np.isfinite(value):
        return "Unknown", "#9c9c9c"
    for upper, label, colour in _AQI_BANDS:
        if value <= upper:
            return label, colour
    return _AQI_BANDS[-1][1], _AQI_BANDS[-1][2]


def compass_point(degrees: float) -> str:
    return _COMPASS[int(((float(degrees) % 360.0) + 22.5) // 45) % 8]


def fmt_value(metric: str, value) -> str:
    """'13.1 °C', '143 AQI', '272° W' ... or an em dash for a missing value."""
    if value is None or not np.isfinite(value):
        return "—"
    info = METRIC_INFO[metric]
    text = f"{float(value):.{info.decimals}f}"
    if metric == "wind_direction":
        return f"{text}° {compass_point(value)}"
    return f"{text} {info.unit}".strip()


def circular_diff(a: float, b: float) -> float:
    """Signed shortest angular difference a - b in degrees, in [-180, 180)."""
    return float((a - b + 180.0) % 360.0 - 180.0)


# --------------------------------------------------------------------------- raw loaders
def _read_json(path: Path, default):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def load_outputs(paths: Paths = Paths()) -> dict:
    data = _read_json(paths.outputs, {})
    return data if isinstance(data, dict) else {}


def load_features(paths: Paths = Paths(), hours: Optional[int] = 24 * 30) -> pd.DataFrame:
    """Newest ``hours`` rows of the feature table (raw metrics + quality columns only)."""
    wanted = ["timestamp", *METRICS, "data_quality_score", "imputed_count", "fallback_count"]
    try:
        try:
            frame = pd.read_parquet(paths.features, columns=wanted)
        except (KeyError, ValueError):
            frame = pd.read_parquet(paths.features)
            frame = frame[[c for c in wanted if c in frame.columns]]
    except Exception:                                           # noqa: BLE001 - any read failure
        return pd.DataFrame(columns=wanted)
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return frame.tail(hours).reset_index(drop=True) if hours else frame


TABLE_COLUMNS = {
    "forecast_ledger": ["forecast_time", "target_time", "metric", "forecast", "model_name", "model_version"],
    "agent_call_log": ["call_id", "timestamp", "agent", "model", "prompt", "response", "latency_ms",
                       "status", "error", "alert_quality_score"],
    "drift_log": ["event_id", "timestamp", "metric", "drift_type", "score", "threshold", "action_taken"],
}
_TIME_COLUMNS = {"forecast_ledger": ["forecast_time", "target_time"], "agent_call_log": ["timestamp"],
                 "drift_log": ["timestamp"]}


def _normalise_table(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    columns = TABLE_COLUMNS[name]
    for column in columns:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[columns].copy()
    for column in _TIME_COLUMNS[name]:
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    return frame.sort_values(_TIME_COLUMNS[name][0]).reset_index(drop=True)


def load_table(name: str, paths: Paths = Paths()) -> pd.DataFrame:
    """One SQLite table, opened read-only (the dashboard can never modify the log)."""
    if name not in TABLE_COLUMNS:
        raise KeyError(f"unknown table {name!r}")
    try:
        uri = f"{Path(paths.db).resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as con:
            frame = pd.read_sql_query(f"SELECT * FROM {name}", con)
    except Exception:                                           # noqa: BLE001 - missing db / table
        frame = pd.DataFrame(columns=TABLE_COLUMNS[name])
    return _normalise_table(frame, name)


def load_history(paths: Paths = Paths()) -> pd.DataFrame:
    """Alerts and reports ever published (``data/agent_history.jsonl``), oldest first."""
    rows = []
    try:
        with open(paths.history, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
    except OSError:
        pass
    columns = ["type", "time", "signature", "source", "quality_score", "texts", "text"]
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    frame = frame[columns].copy()
    frame["time"] = pd.to_datetime(frame["time"], utc=True, errors="coerce")
    return frame.sort_values("time").reset_index(drop=True)


def load_benchmarks(paths: Paths = Paths()) -> pd.DataFrame:
    try:
        frame = pd.read_csv(paths.report / "model_benchmarks.csv")
    except Exception:                                           # noqa: BLE001
        return pd.DataFrame()
    frame["model_label"] = frame["model"].map(FAMILY_LABEL).fillna(frame["model"])
    return frame


def load_eda_summary(paths: Paths = Paths()) -> dict:
    data = _read_json(paths.report / "eda_summary.json", {})
    return data if isinstance(data, dict) else {}


def load_explainability(paths: Paths = Paths()) -> dict:
    data = _read_json(paths.report / "explainability.json", {})
    return data if isinstance(data, dict) else {}


def figure_if_exists(folder: Path, name: str) -> Optional[Path]:
    path = Path(folder) / name
    return path if path.is_file() else None


EDA_FIGURES = (
    ("daily_timeseries.png", "Daily series", "Every metric as a daily mean over the full year."),
    ("distributions.png", "Distributions", "Shape of each metric. Rain and UV are heavily right-skewed."),
    ("outliers_boxplots.png", "Outliers (IQR)", "IQR fences per metric; rain and UV carry the flagged points."),
    ("diurnal_cycles.png", "Diurnal cycles", "Average hour-of-day profile (UTC) of each metric."),
    ("seasonal_cycles.png", "Seasonal cycles", "Monthly means. Temperature and AQI move strongly with season."),
    ("correlation_heatmap.png", "Correlations", "Pearson correlations, wind direction as sin and cos."),
    ("autocorrelation.png", "Autocorrelation", "Persistence at 24h lags motivates the lag features."),
    ("missingness_quality.png", "Missingness and quality", "Imputation and data quality score per hour."),
)


# --------------------------------------------------------------------------- optional Hopsworks
def fetch_hopsworks(timeout_s: float = 25.0) -> dict:
    """Try to read the feature and log tables from Hopsworks without ever blocking the page.

    The read runs in a daemon thread; if it has not finished after ``timeout_s`` seconds the call
    returns ``{"ok": False, "error": "timeout ..."}`` and the dashboard keeps using the committed
    local files. Returns ``{"ok", "error", "seconds", "features", "tables", "fallback_events"}``.
    """
    box: dict = {}

    def worker() -> None:
        try:
            from src.utils.storage import AGENT_CALL_LOG, DRIFT_LOG, FORECAST_LEDGER, Storage
            storage = Storage(local_data=False)
            if storage.backend != "hopsworks":
                box["error"] = f"Hopsworks not configured: {storage.disabled_reason}"
                return
            box["features"] = storage.read_features()
            box["tables"] = {name: storage.read_log(name) for name in (FORECAST_LEDGER, AGENT_CALL_LOG, DRIFT_LOG)}
            events = storage.status()["fallback_events"]
            box["fallback_events"] = events
            if storage.backend != "hopsworks" or events:
                box["error"] = "Hopsworks unavailable, local copy used: " + str(
                    events[-1] if events else storage.disabled_reason)[:200]
        except Exception as exc:                                # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"[:300]

    started = time.perf_counter()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout_s)
    seconds = round(time.perf_counter() - started, 1)
    if thread.is_alive():
        return {"ok": False, "error": f"timeout after {timeout_s:.0f}s (free-tier instance busy or frozen)",
                "seconds": seconds, "features": None, "tables": {}, "fallback_events": []}
    ok = "error" not in box and box.get("features") is not None
    return {"ok": ok, "error": box.get("error", ""), "seconds": seconds, "features": box.get("features"),
            "tables": box.get("tables", {}), "fallback_events": box.get("fallback_events", [])}


# --------------------------------------------------------------------------- forecast view
def hazard_severity_by_metric(outputs: dict) -> dict:
    """Highest active severity per displayed metric (heat index maps onto temperature)."""
    found: dict = {}
    for hazard in outputs.get("hazards", []) or []:
        metric = hazard.get("metric", "")
        metric = "temperature_c" if metric == "heat_index_c" else metric
        if metric not in METRIC_INFO:
            continue
        severity = hazard.get("severity", "advisory")
        if SEVERITY_RANK.get(severity, 0) > SEVERITY_RANK.get(found.get(metric, ""), 0):
            found[metric] = severity
    return found


def forecast_cards(outputs: dict, features: pd.DataFrame) -> list:
    """One dict per metric: current value, 24h forecast, change, champion model and hazard level."""
    forecast = outputs.get("forecast", {}) or {}
    models = outputs.get("models", {}) or {}
    severity = hazard_severity_by_metric(outputs)
    latest = features.iloc[-1] if not features.empty else None
    cards = []
    for metric in METRICS:
        info = METRIC_INFO[metric]
        value = forecast.get(metric)
        value = float(value) if value is not None and np.isfinite(value) else None
        current = float(latest[metric]) if latest is not None and pd.notna(latest.get(metric)) else None
        if value is None or current is None:
            delta = None
        elif metric == "wind_direction":
            delta = circular_diff(value, current)
        else:
            delta = value - current
        meta = models.get(metric, {}) or {}
        cards.append({
            "metric": metric, "label": info.label, "unit": info.unit, "forecast": value, "current": current,
            "delta": delta, "model": FAMILY_LABEL.get(meta.get("model"), meta.get("model") or "—"),
            "version": meta.get("version"), "val_rmse": meta.get("val_rmse"), "severity": severity.get(metric),
            "source": meta.get("source"), "model_error": meta.get("error"),
        })
    return cards


def build_history_chart_frame(features: pd.DataFrame, hours: int) -> pd.DataFrame:
    return features.tail(hours).reset_index(drop=True)


def matured_forecasts(ledger: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Forecasts whose target hour has arrived, joined to the actual value and the naive baseline.

    ``naive`` is the value observed when the forecast was issued (the 24h persistence forecast).
    ``error`` is forecast - actual; wind direction uses the signed circular difference.
    """
    columns = ["forecast_time", "target_time", "metric", "forecast", "model_name", "model_version",
               "actual", "naive", "error", "naive_error"]
    if ledger.empty or features.empty:
        return pd.DataFrame(columns=columns)
    by_time = features.set_index("timestamp")
    rows = []
    for rec in ledger.itertuples(index=False):
        metric = rec.metric
        if metric not in by_time.columns:
            continue
        series = by_time[metric]
        if rec.target_time not in series.index or rec.forecast_time not in series.index:
            continue
        actual, naive = float(series.loc[rec.target_time]), float(series.loc[rec.forecast_time])
        if not (np.isfinite(actual) and np.isfinite(naive) and np.isfinite(rec.forecast)):
            continue
        if metric == "wind_direction":
            err, nerr = circular_diff(rec.forecast, actual), circular_diff(naive, actual)
        else:
            err, nerr = float(rec.forecast) - actual, naive - actual
        rows.append({"forecast_time": rec.forecast_time, "target_time": rec.target_time, "metric": metric,
                     "forecast": float(rec.forecast), "model_name": rec.model_name,
                     "model_version": rec.model_version, "actual": actual, "naive": naive,
                     "error": err, "naive_error": nerr})
    return pd.DataFrame(rows, columns=columns)


def live_skill(matured: pd.DataFrame) -> pd.DataFrame:
    """RMSE of the live forecasts versus the live 24h naive baseline, per metric."""
    if matured.empty:
        return pd.DataFrame(columns=["metric", "n", "rmse", "naive_rmse", "improvement_pct"])
    rows = []
    for metric, group in matured.groupby("metric"):
        rmse = float(np.sqrt(np.mean(np.square(group["error"]))))
        naive = float(np.sqrt(np.mean(np.square(group["naive_error"]))))
        gain = 100.0 * (naive - rmse) / naive if naive > 0 else float("nan")
        rows.append({"metric": metric, "n": int(len(group)), "rmse": rmse, "naive_rmse": naive,
                     "improvement_pct": gain})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- health and quality
def freshness(features: pd.DataFrame, now: Optional[pd.Timestamp] = None) -> dict:
    """Age of the newest feature row: 'live' (<= 3h), 'delayed' (<= 6h) or 'stale'."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    if features.empty:
        return {"age_hours": None, "status": "no data", "latest": None}
    latest = features["timestamp"].max()
    age = float((now - latest) / pd.Timedelta(hours=1))
    status = "live" if age <= 3 else "delayed" if age <= 6 else "stale"
    return {"age_hours": age, "status": status, "latest": latest}


def data_quality_summary(features: pd.DataFrame, eda: dict) -> dict:
    """Latest and aggregate data quality score (0-100)."""
    out = {"latest": None, "mean_24h": None, "mean_7d": None, "min_7d": None, "hours_below_100_7d": None,
           "imputed_cells_7d": None, "fallback_cells_7d": None, "year_mean": None, "year_hours_below_100": None}
    if not features.empty and "data_quality_score" in features:
        score = features["data_quality_score"].astype(float)
        week = features.tail(24 * 7)
        out.update(latest=float(score.iloc[-1]), mean_24h=float(score.tail(24).mean()),
                   mean_7d=float(week["data_quality_score"].mean()), min_7d=float(week["data_quality_score"].min()),
                   hours_below_100_7d=int((week["data_quality_score"] < 100).sum()))
        for column, key in (("imputed_count", "imputed_cells_7d"), ("fallback_count", "fallback_cells_7d")):
            if column in week:
                out[key] = int(week[column].fillna(0).sum())
    quality = (eda or {}).get("quality") or {}
    out["year_mean"] = quality.get("mean_quality")
    out["year_hours_below_100"] = quality.get("hours_below_100")
    return out


def model_versions(paths: Paths = Paths()) -> pd.DataFrame:
    """Every registered version per metric (from ``models/<metric>/v<N>/metadata.json``)."""
    rows = []
    for metric in METRICS:
        for meta_path in sorted((paths.models / metric).glob("v*/metadata.json")):
            meta = _read_json(meta_path, {})
            if not meta:
                continue
            rows.append({"metric": metric, "version": meta.get("version"),
                         "family": FAMILY_LABEL.get(meta.get("model_family"), meta.get("model_family")),
                         "val_rmse": meta.get("val_rmse"), "val_r2": meta.get("val_r2"),
                         "naive_rmse": meta.get("naive_rmse"), "champion": bool(meta.get("is_champion")),
                         "registered_at": meta.get("registered_at"), "train_end": meta.get("train_end")})
    frame = pd.DataFrame(rows, columns=["metric", "version", "family", "val_rmse", "val_r2", "naive_rmse",
                                        "champion", "registered_at", "train_end"])
    if not frame.empty:
        frame["registered_at"] = pd.to_datetime(frame["registered_at"], utc=True, errors="coerce")
    return frame.sort_values(["metric", "version"]).reset_index(drop=True)


# --------------------------------------------------------------------------- agent activity
def alerts_frame(history: pd.DataFrame) -> pd.DataFrame:
    """Published alerts, newest first, with the public text and the audit score."""
    alerts = history[history["type"] == "alert"].copy() if not history.empty else history.copy()
    if alerts.empty:
        return pd.DataFrame(columns=["time", "signature", "source", "quality_score", "public_text"])
    alerts["public_text"] = alerts["texts"].map(lambda t: (t or {}).get("public", "") if isinstance(t, dict) else "")
    return alerts[["time", "signature", "source", "quality_score", "public_text"]].sort_values(
        "time", ascending=False).reset_index(drop=True)


def reports_frame(history: pd.DataFrame) -> pd.DataFrame:
    reports = history[history["type"] == "report"].copy() if not history.empty else history.copy()
    if reports.empty:
        return pd.DataFrame(columns=["time", "source", "text"])
    return reports[["time", "source", "text"]].sort_values("time", ascending=False).reset_index(drop=True)


def llm_summary(calls: pd.DataFrame) -> dict:
    """Totals, failure rate and latency of the logged Groq calls."""
    out = {"calls": 0, "failed": 0, "failure_rate_pct": 0.0, "by_status": {}, "by_agent": pd.DataFrame(),
           "mean_latency_ms": None, "p95_latency_ms": None, "alert_quality_mean": None,
           "alert_quality_min": None, "alert_quality_n": 0}
    if calls.empty:
        return out
    ok = calls["status"].astype(str) == "success"
    out["calls"] = int(len(calls))
    out["failed"] = int((~ok).sum())
    out["failure_rate_pct"] = 100.0 * out["failed"] / out["calls"]
    out["by_status"] = calls["status"].astype(str).value_counts().to_dict()
    latency = pd.to_numeric(calls.loc[ok, "latency_ms"], errors="coerce").dropna()
    if not latency.empty:
        out["mean_latency_ms"] = float(latency.mean())
        out["p95_latency_ms"] = float(latency.quantile(0.95))
    grouped = calls.assign(ok=ok, latency=pd.to_numeric(calls["latency_ms"], errors="coerce")).groupby("agent")
    out["by_agent"] = grouped.agg(calls=("call_id", "count"), failed=("ok", lambda s: int((~s).sum())),
                                  mean_latency_ms=("latency", "mean")).reset_index()
    scores = pd.to_numeric(calls.loc[calls["agent"] == "alert_agent", "alert_quality_score"], errors="coerce").dropna()
    if not scores.empty:
        out.update(alert_quality_mean=float(scores.mean()), alert_quality_min=float(scores.min()),
                   alert_quality_n=int(len(scores)))
    return out


def drift_summary(drift_log: pd.DataFrame) -> dict:
    """Counts of drift events by type and action (baseline 'none' rows are not events)."""
    out = {"events": 0, "by_type": {}, "by_metric": {}, "retrains": 0, "model_drift": 0, "data_drift": 0}
    if drift_log.empty:
        return out
    flagged = drift_log[drift_log["action_taken"].astype(str) != "none"]
    out["events"] = int(len(flagged))
    out["by_type"] = flagged["drift_type"].astype(str).value_counts().to_dict()
    out["by_metric"] = flagged["metric"].astype(str).value_counts().to_dict()
    out["retrains"] = int(flagged["action_taken"].astype(str).str.startswith("retrain_triggered").sum())
    out["model_drift"] = int(flagged["drift_type"].astype(str).str.startswith("model").sum())
    out["data_drift"] = int(flagged["drift_type"].astype(str).str.startswith("data").sum())
    return out


def ops_summary(paths: Paths = Paths()) -> dict:
    """Operational statistics of the unattended run, used by the dashboard and the Jan 9 script."""
    features = load_features(paths, hours=None)
    ledger = load_table("forecast_ledger", paths)
    calls = load_table("agent_call_log", paths)
    drift = load_table("drift_log", paths)
    history = load_history(paths)
    alerts = history[history["type"] == "alert"] if not history.empty else history
    reports = history[history["type"] == "report"] if not history.empty else history
    llm = llm_summary(calls)
    drifts = drift_summary(drift)
    versions = model_versions(paths)
    live = features[features["timestamp"] >= GO_LIVE] if not features.empty else features
    matured = matured_forecasts(ledger, features)
    skill = live_skill(matured)
    promotions = {}
    if not versions.empty:
        for metric, group in versions.groupby("metric"):
            champion = group[group["champion"]]
            promotions[metric] = {"versions": int(len(group)),
                                  "champion_version": int(champion["version"].iloc[-1]) if not champion.empty else None,
                                  "champion_family": champion["family"].iloc[-1] if not champion.empty else None,
                                  "champion_val_rmse": float(champion["val_rmse"].iloc[-1]) if not champion.empty else None}
    template_alerts = int((alerts["source"] == "template").sum()) if not alerts.empty else 0
    template_reports = int((reports["source"] == "template").sum()) if not reports.empty else 0
    return {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "first_forecast": ledger["forecast_time"].min().isoformat() if not ledger.empty else None,
        "last_forecast": ledger["forecast_time"].max().isoformat() if not ledger.empty else None,
        "hourly_forecast_runs": int(ledger["forecast_time"].nunique()) if not ledger.empty else 0,
        "live_feature_rows": int(len(live)),
        "live_mean_data_quality": float(live["data_quality_score"].mean()) if not live.empty else None,
        "live_hours_below_100": int((live["data_quality_score"] < 100).sum()) if not live.empty else 0,
        "alerts_fired": int(len(alerts)),
        "alerts_from_llm": int((alerts["source"] == "llm").sum()) if not alerts.empty else 0,
        "alerts_from_template": template_alerts,
        "reports_written": int(len(reports)),
        "reports_from_template": template_reports,
        "alert_quality_mean": llm["alert_quality_mean"], "alert_quality_min": llm["alert_quality_min"],
        "alert_quality_n": llm["alert_quality_n"],
        "llm_calls": llm["calls"], "llm_failed": llm["failed"], "llm_failure_rate_pct": llm["failure_rate_pct"],
        "llm_by_status": llm["by_status"], "llm_mean_latency_ms": llm["mean_latency_ms"],
        "llm_p95_latency_ms": llm["p95_latency_ms"],
        "drift_events": drifts["events"], "data_drift_events": drifts["data_drift"],
        "model_drift_events": drifts["model_drift"], "retrains_triggered": drifts["retrains"],
        "drift_by_metric": drifts["by_metric"],
        "matured_forecasts": int(len(matured)),
        "live_skill": skill.to_dict(orient="records"),
        "model_registry": promotions,
    }


# --------------------------------------------------------------------------- helpers for the UI
def relative_age(ts, now: Optional[pd.Timestamp] = None) -> str:
    """'12 min ago', '3 h ago', '2 d ago'."""
    if ts is None or pd.isna(ts):
        return "unknown"
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    minutes = max(0.0, float((now - pd.Timestamp(ts)) / pd.Timedelta(minutes=1)))
    if minutes < 90:
        return f"{int(round(minutes))} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f} h ago"
    return f"{minutes / 1440:.0f} d ago"


def pkt(ts) -> str:
    """'Tue 29 Dec, 14:00 PKT' for a UTC timestamp."""
    if ts is None or pd.isna(ts):
        return "—"
    local = pd.Timestamp(ts).tz_convert("UTC") + pd.Timedelta(hours=5)
    return f"{local:%a %d %b, %H:%M} PKT"
