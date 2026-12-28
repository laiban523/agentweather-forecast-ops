"""Data drift (PSI + KS) and model drift (rolling error) detection.

Data drift
    Reference = the labelled rows of the 28 days before the current window (the data the
    champions were trained on most recently); current = the newest 14 days of live features.
    A recent-past reference (not the whole year) keeps Islamabad's slow seasonal trend from
    flagging drift every day. For each metric:
      * PSI over 10 reference-quantile bins; drift when PSI >= 0.25 (industry rule of thumb:
        <0.1 stable, 0.1-0.25 moderate, >=0.25 major shift). PSI >= 1.0 is "severe".
      * two-sample Kolmogorov-Smirnov test; drift when p < 0.01 AND statistic >= 0.30
        (the statistic condition stops tiny, statistically "significant" wiggles on big samples).
    Wind direction is circular, so it is tested through its sin and cos components and
    reported as one metric (the larger score).

Model drift
    Forecasts in the ledger whose target time has passed are scored against what was observed
    (wind direction with circular error). Rolling RMSE over the newest 72 hours of matured
    forecasts is compared with the champion's validation RMSE: drift when it exceeds
    ``MODEL_DRIFT_RATIO`` x validation RMSE.

Islamabad's weather is not stationary: on the year of history we have, the 0.25 PSI flag fires
for 3+ metrics on most days (smog episodes, fronts). Flags are therefore LOGGED (at most once
per metric per day), but retraining is requested only when model drift hits any metric, or
SEVERE data drift (PSI >= 1.0) hits at least ``DATA_DRIFT_MIN_METRICS`` metrics at once, unless a retrain was already requested in the last
``RETRAIN_COOLDOWN_H`` hours (stops the hourly job from re-triggering training in a loop).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.utils.storage import new_id

PSI_BINS = 10
PSI_THRESHOLD = 0.25
PSI_SEVERE = 1.0
KS_P_THRESHOLD = 0.01
KS_STAT_THRESHOLD = 0.30
REFERENCE_DAYS = 28
CURRENT_HOURS = 336
MIN_REFERENCE_ROWS = 168
MIN_CURRENT_ROWS = 48
MODEL_WINDOW_H = 72
MIN_MATURED_FORECASTS = 24
MODEL_DRIFT_RATIO = 1.5
DATA_DRIFT_MIN_METRICS = 5
RETRAIN_COOLDOWN_H = 6
EPS = 1e-4

DATA_COLUMNS = {
    "aqi": ["aqi"], "temperature_c": ["temperature_c"], "precipitation_mm": ["precipitation_mm"],
    "rain_probability_pct": ["rain_probability_pct"], "humidity_pct": ["humidity_pct"],
    "uv_index": ["uv_index"], "wind_speed": ["wind_speed"],
    "wind_direction": ["wind_dir_sin", "wind_dir_cos"],
}


def psi(reference: np.ndarray, current: np.ndarray, bins: int = PSI_BINS) -> float:
    """Population Stability Index of ``current`` against ``reference`` (quantile bins)."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference, current = reference[np.isfinite(reference)], current[np.isfinite(current)]
    if len(reference) < 2 or len(current) < 2:
        return float("nan")
    edges = np.unique(np.quantile(reference, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 3:                                   # (almost) constant reference
        edges = np.array([-np.inf, np.median(reference), np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, EPS, None), np.clip(cur_share, EPS, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_test(reference: np.ndarray, current: np.ndarray) -> tuple:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference, current = reference[np.isfinite(reference)], current[np.isfinite(current)]
    if len(reference) < 2 or len(current) < 2:
        return float("nan"), float("nan")
    result = stats.ks_2samp(reference, current)
    return float(result.statistic), float(result.pvalue)


@dataclass
class DriftReport:
    events: list = field(default_factory=list)           # drift_log rows
    data_drift: dict = field(default_factory=dict)       # metric -> detail
    model_drift: dict = field(default_factory=dict)
    skipped: dict = field(default_factory=dict)
    drifted_data_metrics: list = field(default_factory=list)
    severe_data_metrics: list = field(default_factory=list)
    drifted_model_metrics: list = field(default_factory=list)
    retrain_triggered: bool = False
    retrain_reason: str = ""

    def to_dict(self) -> dict:
        return {
            "data_drift": self.data_drift, "model_drift": self.model_drift, "skipped": self.skipped,
            "drifted_data_metrics": self.drifted_data_metrics,
            "severe_data_metrics": self.severe_data_metrics,
            "drifted_model_metrics": self.drifted_model_metrics,
            "retrain_triggered": self.retrain_triggered, "retrain_reason": self.retrain_reason,
        }


def _event(now, metric, drift_type, score, threshold, action) -> dict:
    return {"event_id": new_id(), "timestamp": now, "metric": metric, "drift_type": drift_type,
            "score": None if score is None or not np.isfinite(score) else float(score),
            "threshold": float(threshold), "action_taken": action}


# --------------------------------------------------------------------------- data drift
def check_data_drift(features: pd.DataFrame, now: pd.Timestamp, report: DriftReport) -> None:
    live = features[features["timestamp"] <= now]
    if live.empty:
        report.skipped["data_drift"] = "no features"
        return
    window_end = live["timestamp"].max()
    cur_start = window_end - pd.Timedelta(hours=CURRENT_HOURS - 1)
    ref_end = cur_start
    ref_start = ref_end - pd.Timedelta(days=REFERENCE_DAYS)
    labelled = live[live["has_target"].astype(bool)] if "has_target" in live else live
    reference = labelled[(labelled["timestamp"] >= ref_start) & (labelled["timestamp"] < ref_end)]
    current = live[live["timestamp"] >= cur_start]
    if len(reference) < MIN_REFERENCE_ROWS or len(current) < MIN_CURRENT_ROWS:
        report.skipped["data_drift"] = (f"not enough data (reference {len(reference)}/{MIN_REFERENCE_ROWS}, "
                                        f"current {len(current)}/{MIN_CURRENT_ROWS})")
        return
    for metric, columns in DATA_COLUMNS.items():
        best = None
        for col in columns:
            if col not in features:
                continue
            p = psi(reference[col].to_numpy(), current[col].to_numpy())
            ks_stat, ks_p = ks_test(reference[col].to_numpy(), current[col].to_numpy())
            drifted_psi = bool(np.isfinite(p) and p >= PSI_THRESHOLD)
            drifted_ks = bool(np.isfinite(ks_p) and ks_p < KS_P_THRESHOLD and ks_stat >= KS_STAT_THRESHOLD)
            cand = {"column": col, "psi": p, "ks_statistic": ks_stat, "ks_p_value": ks_p,
                    "drift_psi": drifted_psi, "drift_ks": drifted_ks}
            if best is None or (np.nan_to_num(p) > np.nan_to_num(best["psi"])):
                best = cand
        if best is None:
            continue
        best["drifted"] = best["drift_psi"] or best["drift_ks"]
        report.data_drift[metric] = best
        best["severe"] = bool(np.isfinite(best["psi"]) and best["psi"] >= PSI_SEVERE)
        if best["drifted"]:
            report.drifted_data_metrics.append(metric)
        if best["severe"]:
            report.severe_data_metrics.append(metric)


# --------------------------------------------------------------------------- model drift
def _observed(features: pd.DataFrame, metric: str) -> pd.Series:
    series = features.set_index("timestamp")[metric].astype(float)
    return series[~series.index.duplicated(keep="last")]


def rolling_errors(ledger: pd.DataFrame, features: pd.DataFrame, now: pd.Timestamp, metric: str) -> np.ndarray:
    """Forecast errors (forecast - observed) for the matured forecasts of the last 72h."""
    if ledger is None or ledger.empty:
        return np.array([])
    rows = ledger[(ledger["metric"] == metric) & (ledger["target_time"] <= now)
                  & (ledger["target_time"] > now - pd.Timedelta(hours=MODEL_WINDOW_H))]
    if rows.empty:
        return np.array([])
    observed = _observed(features, metric)
    actual = rows["target_time"].map(observed)
    mask = actual.notna() & rows["forecast"].notna()
    forecast, actual = rows.loc[mask, "forecast"].to_numpy(float), actual[mask].to_numpy(float)
    if metric == "wind_direction":
        return (forecast - actual + 180.0) % 360.0 - 180.0
    return forecast - actual


def check_model_drift(ledger: pd.DataFrame, features: pd.DataFrame, now: pd.Timestamp,
                      champions: dict, report: DriftReport) -> None:
    for metric in config.RAW_METRICS:
        champ = champions.get(metric)
        val_rmse = None if not champ else champ.get("val_rmse")
        try:
            val_rmse = float(val_rmse)
        except (TypeError, ValueError):
            val_rmse = None
        if not val_rmse or not np.isfinite(val_rmse) or val_rmse <= 0:
            report.skipped[f"model_drift:{metric}"] = "no champion validation RMSE (naive baseline serving)"
            continue
        errors = rolling_errors(ledger, features, now, metric)
        if len(errors) < MIN_MATURED_FORECASTS:
            report.skipped[f"model_drift:{metric}"] = f"only {len(errors)}/{MIN_MATURED_FORECASTS} matured forecasts"
            continue
        rmse = float(np.sqrt(np.mean(errors ** 2)))
        limit = MODEL_DRIFT_RATIO * val_rmse
        drifted = rmse > limit
        report.model_drift[metric] = {"rolling_rmse": rmse, "validation_rmse": val_rmse, "threshold": limit,
                                      "matured_forecasts": int(len(errors)), "drifted": bool(drifted)}
        if drifted:
            report.drifted_model_metrics.append(metric)


# --------------------------------------------------------------------------- orchestration
def recently_triggered(drift_log: pd.DataFrame, now: pd.Timestamp) -> bool:
    if drift_log is None or drift_log.empty:
        return False
    recent = drift_log[(drift_log["timestamp"] >= now - pd.Timedelta(hours=RETRAIN_COOLDOWN_H))
                       & (drift_log["action_taken"].astype(str).str.startswith("retrain_triggered"))]
    return not recent.empty


def _logged_today(drift_log: pd.DataFrame, metric: str, drift_type: str, now: pd.Timestamp) -> bool:
    """True when this metric/type already has a drift event in the last 24 hours."""
    if drift_log is None or drift_log.empty:
        return False
    recent = drift_log[(drift_log["timestamp"] >= now - pd.Timedelta(hours=24))
                       & (drift_log["metric"] == metric) & (drift_log["drift_type"] == drift_type)
                       & (drift_log["action_taken"] != "none")]
    return not recent.empty


def detect_drift(features: pd.DataFrame, ledger: pd.DataFrame, champions: dict, drift_log: pd.DataFrame,
                 now: Optional[pd.Timestamp] = None, log_baseline: bool = True) -> DriftReport:
    """Run both checks and build the drift_log rows.

    Drift events are logged (a metric's repeated flag at most once per 24h unless it triggers a
    retrain). One 'none' baseline row per non-drifted metric is logged on the first run of each
    UTC day so the dashboard can chart the scores."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    report = DriftReport()
    check_data_drift(features, now, report)
    check_model_drift(ledger, features, now, champions, report)

    trigger_reason = ""
    if report.drifted_model_metrics:
        trigger_reason = "model drift: " + ", ".join(report.drifted_model_metrics)
    elif len(report.severe_data_metrics) >= DATA_DRIFT_MIN_METRICS:
        trigger_reason = "severe data drift (PSI >= 1.0) in " + ", ".join(report.severe_data_metrics)
    cooling = bool(trigger_reason) and recently_triggered(drift_log, now)
    report.retrain_triggered = bool(trigger_reason) and not cooling
    report.retrain_reason = trigger_reason if report.retrain_triggered else (
        f"{trigger_reason} (retrain already requested in the last {RETRAIN_COOLDOWN_H}h)" if cooling else "")
    action_for_drift = ("retrain_triggered" if report.retrain_triggered
                        else "drift_noted_no_retrain" if trigger_reason else "drift_noted")

    for metric, d in report.data_drift.items():
        if not d["drifted"]:
            continue
        action = action_for_drift if metric in report.severe_data_metrics else "drift_noted"
        for flag, dtype, score, threshold in (("drift_psi", "data_psi", d["psi"], PSI_THRESHOLD),
                                              ("drift_ks", "data_ks", d["ks_statistic"], KS_STAT_THRESHOLD)):
            if d[flag] and (action.startswith("retrain") or not _logged_today(drift_log, metric, dtype, now)):
                report.events.append(_event(now, metric, dtype, score, threshold, action))
    for metric, d in report.model_drift.items():
        if d["drifted"]:
            report.events.append(_event(now, metric, "model_rolling_rmse", d["rolling_rmse"], d["threshold"],
                                        "retrain_triggered" if report.retrain_triggered else "drift_noted_no_retrain"))

    if log_baseline and not any(e["action_taken"] == "none" for e in report.events):
        today = now.normalize()
        have_today = (drift_log is not None and not drift_log.empty
                      and bool(((drift_log["timestamp"] >= today) & (drift_log["action_taken"] == "none")).any()))
        if not have_today:
            for metric, d in report.data_drift.items():
                if not d["drifted"]:
                    report.events.append(_event(now, metric, "data_psi", d["psi"], PSI_THRESHOLD, "none"))
            for metric, d in report.model_drift.items():
                if not d["drifted"]:
                    report.events.append(_event(now, metric, "model_rolling_rmse", d["rolling_rmse"], d["threshold"], "none"))
    return report
