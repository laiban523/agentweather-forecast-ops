"""The AgentWeather LangGraph workflow.

    START -> forecast_agent -> alert_agent -> drift_agent -> weather_report_agent -> END

All four nodes read and write ONE shared state (``AgentState``) backed by ``Storage``:

* forecast_agent        loads the champion of each of the 8 columns from the Model Registry
                        (Hopsworks, local fallback), forecasts 24h ahead from the newest live
                        feature row, and records every forecast for the forecast_ledger.
* alert_agent           deterministic hazard rules (rules.py) decide WHAT is dangerous; Groq only
                        phrases the advisory; the LLM-as-a-Judge auditor (judge.py) verifies it
                        and logs ``alert_quality_score``; a hard-coded template is the fallback.
* drift_agent           data drift (PSI/KS) and model drift (rolling error vs validation RMSE);
                        sets ``retrain_triggered`` and logs to drift_log.
* weather_report_agent  news-style report, written daily and immediately when a NEW alert fires.

``dry_run=True`` executes everything (including the LLM calls) but writes NOTHING: no ledger, no
call log, no drift log, no output files. The dashboard's what-if simulator relies on this.
Every node catches its own errors and records them in ``state["errors"]``, so one failing agent
never stops the others and the run is always logged.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

from src import config
from src.agents import drift as drift_mod
from src.agents import rules, writers
from src.agents.llm import GroqClient
from src.training import common
from src.training.models import load_forecaster
from src.utils.storage import AGENT_CALL_LOG, DRIFT_LOG, FORECAST_LEDGER, Storage

logger = logging.getLogger("agentweather.agents")

OUTPUTS_FILE = "agent_outputs.json"
HISTORY_FILE = "agent_history.jsonl"
STALE_FEATURE_HOURS = 3.0
NAIVE = "naive_persistence"


class AgentState(TypedDict, total=False):
    # inputs
    mode: str                    # "hourly" | "daily"
    dry_run: bool
    force_report: bool
    # forecast agent
    issue_time: Any              # pd.Timestamp of the newest feature row (when the forecast is issued)
    target_time: Any
    forecast: dict               # {metric: value} 24h ahead, physical units
    model_info: dict             # {metric: {model, version, val_rmse, source, error}}
    stale_hours: float
    ledger_rows: list
    # alert agent
    hazards: list                # list of Hazard.to_dict()
    hazard_signature: str
    is_new_alert: bool
    alert: dict                  # published text per audience
    alert_source: str
    alert_reason: str
    alert_audit: Optional[dict]
    alert_quality_score: Optional[float]
    # drift agent
    drift: dict
    drift_events: list
    retrain_triggered: bool
    # report agent
    report: str
    report_source: str
    report_reason: str
    # bookkeeping
    errors: list


@dataclass
class AgentContext:
    storage: Optional[Storage]
    client: GroqClient
    dry_run: bool = False
    now: Optional[pd.Timestamp] = None
    forecast_override: Optional[dict] = None       # tests / what-if: skip the models, use these values
    outputs_path: Optional[Path] = None
    history_path: Optional[Path] = None
    features: Optional[pd.DataFrame] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.now = pd.Timestamp.now(tz="UTC") if self.now is None else pd.Timestamp(self.now).tz_convert("UTC")
        base = Path(self.storage.data_dir) if self.storage is not None else Path(config.DATA_DIR)
        self.outputs_path = Path(self.outputs_path) if self.outputs_path else base / OUTPUTS_FILE
        self.history_path = Path(self.history_path) if self.history_path else base / HISTORY_FILE


# --------------------------------------------------------------------------- output store
def read_outputs(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _atomic_write(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=_json_default)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _iso(ts) -> Optional[str]:
    return None if ts is None else pd.Timestamp(ts).isoformat()


# --------------------------------------------------------------------------- forecast agent
def _naive_value(live: pd.DataFrame, metric: str) -> float:
    return float(live.iloc[-1][metric])


def _forecast_metric(ctx: AgentContext, metric: str, frame: pd.DataFrame, live: pd.DataFrame) -> tuple:
    """(value, info) for one metric: champion forecast, else naive persistence (never raises)."""
    spec = common.TARGET_SPECS[metric]
    info = {"model": NAIVE, "version": None, "val_rmse": None, "source": "fallback", "error": None}
    try:
        champion = ctx.storage.get_champion(metric)
        if champion is None:
            info["error"] = "no champion in the registry"
        else:
            path = ctx.storage.load_champion_artifact(metric)
            if path is None:
                info["error"] = "champion artifact not found"
            else:
                forecaster = load_forecaster(path, champion.get("model_family"))
                raw = forecaster.predict(live, frame)
                value = float(common.finalise_predictions(spec, raw)[0])
                if not np.isfinite(value):
                    raise ValueError("model returned a non-finite forecast")
                info.update({"model": champion.get("model_family") or "champion",
                             "version": champion.get("version"),
                             "val_rmse": champion.get("val_rmse"),
                             "source": champion.get("source", "registry"), "error": None})
                return value, info
    except Exception as exc:                                  # noqa: BLE001 - fall back, keep going
        info["error"] = f"{type(exc).__name__}: {exc}"[:240]
        logger.warning("%s: champion forecast failed (%s); using naive persistence", metric, info["error"])
    value = _naive_value(live, metric)
    return (value if np.isfinite(value) else float("nan")), info


def make_forecast_node(ctx: AgentContext):
    def forecast_agent(state: AgentState) -> dict:
        errors = list(state.get("errors", []))
        try:
            if ctx.forecast_override is not None:
                issue = ctx.now.floor("h")
                values = {m: float(ctx.forecast_override[m]) for m in config.RAW_METRICS if m in ctx.forecast_override}
                info = {m: {"model": "override", "version": None, "val_rmse": None, "source": "override", "error": None}
                        for m in values}
                return {"issue_time": issue, "target_time": issue + pd.Timedelta(hours=config.HORIZON_HOURS),
                        "forecast": values, "model_info": info, "stale_hours": 0.0, "ledger_rows": []}

            frame = common.load_frame(ctx.storage)
            ctx.features = frame
            live = frame.tail(1)
            issue = pd.Timestamp(live["timestamp"].iloc[0])
            stale = float((ctx.now - issue) / pd.Timedelta(hours=1))
            if stale > STALE_FEATURE_HOURS:
                errors.append(f"forecast_agent: newest features are {stale:.1f}h old (ingestion may be failing)")
            target = issue + pd.Timedelta(hours=config.HORIZON_HOURS)

            values, info, ledger = {}, {}, []
            for metric in config.RAW_METRICS:
                value, meta = _forecast_metric(ctx, metric, frame, live)
                info[metric] = meta
                if np.isfinite(value):
                    values[metric] = value
                    ledger.append({"forecast_time": issue, "target_time": target, "metric": metric,
                                   "forecast": value, "model_name": meta["model"],
                                   "model_version": None if meta["version"] is None else str(meta["version"])})
                else:
                    errors.append(f"forecast_agent: no usable forecast for {metric}")
            return {"issue_time": issue, "target_time": target, "forecast": values, "model_info": info,
                    "stale_hours": stale, "ledger_rows": ledger, "errors": errors}
        except Exception as exc:                              # noqa: BLE001
            logger.error("forecast_agent failed: %s", exc)
            errors.append(f"forecast_agent: {type(exc).__name__}: {exc}")
            return {"forecast": {}, "model_info": {}, "ledger_rows": [], "errors": errors}

    return forecast_agent


# --------------------------------------------------------------------------- alert agent
def make_alert_node(ctx: AgentContext):
    def alert_agent(state: AgentState) -> dict:
        errors = list(state.get("errors", []))
        forecast = state.get("forecast") or {}
        if not forecast:
            return {"hazards": [], "hazard_signature": "", "is_new_alert": False, "alert": {},
                    "alert_source": "none", "alert_reason": "no forecast available", "alert_audit": None,
                    "alert_quality_score": None, "errors": errors}
        try:
            hazards = rules.evaluate_forecast(forecast)
            signature = rules.hazard_signature(hazards)
            previous = read_outputs(ctx.outputs_path).get("alert", {}) if not ctx.dry_run else {}
            is_new = bool(hazards) and (ctx.dry_run or signature != previous.get("signature"))
            update = {"hazards": [h.to_dict() for h in hazards], "hazard_signature": signature,
                      "is_new_alert": is_new, "alert_audit": None, "alert_quality_score": None}

            if hazards and not is_new:                           # same alert as last hour: keep its text
                update.update(alert=previous.get("texts", {}), alert_source=previous.get("source", "unchanged"),
                              alert_reason="unchanged since last run", alert_audit=previous.get("audit"),
                              alert_quality_score=previous.get("quality_score"))
                return {**update, "errors": errors}
            if not hazards and not ctx.dry_run:
                update.update(alert={}, alert_source="none", alert_reason="no hazards forecast")
                return {**update, "errors": errors}

            outcome = writers.produce_alert(ctx.client, forecast, hazards, state.get("target_time"),
                                            allow_all_clear=ctx.dry_run)
            update.update(alert=outcome.texts, alert_source=outcome.source, alert_reason=outcome.reason,
                          alert_audit=outcome.audit, alert_quality_score=outcome.quality_score)
            return {**update, "errors": errors}
        except Exception as exc:                              # noqa: BLE001
            logger.error("alert_agent failed: %s", exc)
            errors.append(f"alert_agent: {type(exc).__name__}: {exc}")
            hazards = rules.evaluate_forecast(forecast) if forecast else []
            return {"hazards": [h.to_dict() for h in hazards], "hazard_signature": rules.hazard_signature(hazards),
                    "is_new_alert": False, "alert": rules.template_alert(forecast, hazards, state.get("target_time")),
                    "alert_source": "template", "alert_reason": f"alert_agent error: {exc}",
                    "alert_audit": None, "alert_quality_score": None, "errors": errors}

    return alert_agent


# --------------------------------------------------------------------------- drift agent
def make_drift_node(ctx: AgentContext):
    def drift_agent(state: AgentState) -> dict:
        errors = list(state.get("errors", []))
        if ctx.forecast_override is not None or ctx.storage is None:
            return {"drift": {"skipped": "forecast override: drift is not evaluated"}, "drift_events": [],
                    "retrain_triggered": False, "errors": errors}
        try:
            features = ctx.features if ctx.features is not None else common.load_frame(ctx.storage)
            window_start = ctx.now - pd.Timedelta(days=7)
            ledger = ctx.storage.read_log(FORECAST_LEDGER, since=window_start)
            history = ctx.storage.read_log(DRIFT_LOG, since=ctx.now - pd.Timedelta(days=2))
            champions = {m: {"val_rmse": i.get("val_rmse")} for m, i in (state.get("model_info") or {}).items()}
            # forecasts from THIS run are not matured yet, but include them so a dry-run sees them
            report = drift_mod.detect_drift(features, ledger, champions, history, now=ctx.now)
            return {"drift": report.to_dict(), "drift_events": report.events,
                    "retrain_triggered": report.retrain_triggered, "errors": errors}
        except Exception as exc:                              # noqa: BLE001
            logger.error("drift_agent failed: %s", exc)
            errors.append(f"drift_agent: {type(exc).__name__}: {exc}")
            return {"drift": {"error": str(exc)}, "drift_events": [], "retrain_triggered": False, "errors": errors}

    return drift_agent


# --------------------------------------------------------------------------- weather report agent
def make_report_node(ctx: AgentContext):
    def weather_report_agent(state: AgentState) -> dict:
        errors = list(state.get("errors", []))
        forecast = state.get("forecast") or {}
        due = state.get("force_report") or state.get("is_new_alert")
        if not forecast or not due:
            return {"report": "", "report_source": "none",
                    "report_reason": "no forecast" if not forecast else "not due (no new alert, not the daily run)",
                    "errors": errors}
        try:
            hazards = [rules.Hazard(**h) for h in state.get("hazards", [])]
            outcome = writers.produce_report(ctx.client, forecast, hazards, state.get("issue_time"),
                                             state.get("target_time"), state.get("alert") or None)
            return {"report": outcome.text, "report_source": outcome.source, "report_reason": outcome.reason,
                    "errors": errors}
        except Exception as exc:                              # noqa: BLE001
            logger.error("weather_report_agent failed: %s", exc)
            errors.append(f"weather_report_agent: {type(exc).__name__}: {exc}")
            hazards = [rules.Hazard(**h) for h in state.get("hazards", [])]
            return {"report": rules.template_report(forecast, hazards, state.get("target_time")),
                    "report_source": "template", "report_reason": f"report agent error: {exc}", "errors": errors}

    return weather_report_agent


# --------------------------------------------------------------------------- graph
def build_graph(ctx: AgentContext):
    graph = StateGraph(AgentState)
    graph.add_node("forecast_agent", make_forecast_node(ctx))
    graph.add_node("alert_agent", make_alert_node(ctx))
    graph.add_node("drift_agent", make_drift_node(ctx))
    graph.add_node("weather_report_agent", make_report_node(ctx))
    graph.add_edge(START, "forecast_agent")
    graph.add_edge("forecast_agent", "alert_agent")
    graph.add_edge("alert_agent", "drift_agent")
    graph.add_edge("drift_agent", "weather_report_agent")
    graph.add_edge("weather_report_agent", END)
    return graph.compile()


# --------------------------------------------------------------------------- persistence
def _persist(ctx: AgentContext, state: dict) -> dict:
    """Write everything this run produced. Returns a summary of what was stored."""
    summary = {"ledger": 0, "agent_call_log": 0, "drift_log": 0, "outputs": False}
    storage = ctx.storage
    if ctx.dry_run or storage is None:
        return summary

    ledger = pd.DataFrame(state.get("ledger_rows") or [])
    if not ledger.empty:
        summary["ledger"] = storage.append_log(FORECAST_LEDGER, ledger)["rows"]
    calls = ctx.client.frame()
    if not calls.empty:
        summary["agent_call_log"] = storage.append_log(AGENT_CALL_LOG, calls)["rows"]
    events = pd.DataFrame(state.get("drift_events") or [])
    if not events.empty:
        summary["drift_log"] = storage.append_log(DRIFT_LOG, events)["rows"]

    previous = read_outputs(ctx.outputs_path)
    out = dict(previous)
    out.update({
        "updated_at": _iso(ctx.now), "mode": state.get("mode"), "issue_time": _iso(state.get("issue_time")),
        "target_time": _iso(state.get("target_time")), "forecast": state.get("forecast", {}),
        "models": state.get("model_info", {}), "hazards": state.get("hazards", []),
        "drift": state.get("drift", {}), "retrain_triggered": bool(state.get("retrain_triggered")),
        "errors": state.get("errors", []), "llm": ctx.client.stats(),
    })
    if state.get("forecast"):
        if state.get("hazards"):
            if state.get("is_new_alert"):
                out["alert"] = {"signature": state.get("hazard_signature"), "issued_at": _iso(ctx.now),
                                "texts": state.get("alert", {}), "source": state.get("alert_source"),
                                "reason": state.get("alert_reason"), "audit": state.get("alert_audit"),
                                "quality_score": state.get("alert_quality_score")}
        else:
            out["alert"] = {"signature": "", "issued_at": _iso(ctx.now), "texts": {}, "source": "none",
                            "reason": "no hazards forecast", "audit": None, "quality_score": None}
    if state.get("report"):
        out["report"] = {"text": state["report"], "source": state.get("report_source"),
                         "reason": state.get("report_reason"), "generated_at": _iso(ctx.now),
                         "trigger": "daily" if state.get("force_report") else "new_alert",
                         "target_time": _iso(state.get("target_time"))}
    _atomic_write(ctx.outputs_path, out)
    summary["outputs"] = True

    history = []
    if state.get("is_new_alert") and state.get("hazards"):
        history.append({"type": "alert", "time": _iso(ctx.now), "signature": state.get("hazard_signature"),
                        "source": state.get("alert_source"), "quality_score": state.get("alert_quality_score"),
                        "texts": state.get("alert", {})})
    if state.get("report"):
        history.append({"type": "report", "time": _iso(ctx.now), "source": state.get("report_source"),
                        "text": state["report"]})
    if history:
        ctx.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(ctx.history_path, "a", encoding="utf-8") as fh:
            for item in history:
                fh.write(json.dumps(item, default=_json_default) + "\n")
    return summary


def run_pipeline(storage: Optional[Storage], client: Optional[GroqClient] = None, mode: str = "hourly",
                 dry_run: bool = False, now: Optional[pd.Timestamp] = None,
                 forecast_override: Optional[dict] = None, outputs_path: Optional[Path] = None) -> dict:
    """Run the 4-node workflow once and persist the results (unless ``dry_run``)."""
    client = client or GroqClient()
    ctx = AgentContext(storage=storage, client=client, dry_run=dry_run, now=now,
                       forecast_override=forecast_override, outputs_path=outputs_path)
    app = build_graph(ctx)
    initial: AgentState = {"mode": mode, "dry_run": dry_run, "force_report": mode == "daily", "errors": []}
    try:
        state = dict(app.invoke(initial))
    except Exception as exc:                                   # noqa: BLE001 - last resort, still log LLM calls
        logger.error("agent graph crashed: %s\n%s", exc, traceback.format_exc())
        state = {**initial, "errors": [f"graph: {type(exc).__name__}: {exc}"], "forecast": {}}
    try:
        state["persisted"] = _persist(ctx, state)
    except Exception as exc:                                   # noqa: BLE001
        logger.error("persisting agent results failed: %s", exc)
        state.setdefault("errors", []).append(f"persist: {type(exc).__name__}: {exc}")
        state["persisted"] = {"error": str(exc)}
    state["llm"] = client.stats()
    return state
