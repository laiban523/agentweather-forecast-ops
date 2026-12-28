"""What-if hazard simulator.

Runs the REAL four-node LangGraph workflow (forecast -> alert -> drift -> report) with
``dry_run=True`` and the forecast replaced by the slider values. Because ``storage`` is ``None`` and
``dry_run`` is on, the run can read nothing from and write nothing to the production feature store,
forecast ledger, call log, drift log or ``agent_outputs.json``. The Groq calls (alert draft, the
LLM-as-a-Judge audit, the report) are real and live in memory only.

``fingerprint`` hashes the production files so the dashboard (and the tests) can prove that a
simulation left them byte-identical.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from src import config
from src.agents import rules
from src.agents.graph import run_pipeline
from src.agents.llm import GroqClient
from src.dashboard.data import Paths


@dataclass(frozen=True)
class Slider:
    key: str
    label: str
    unit: str
    low: float
    high: float
    step: float
    default: float
    advanced: bool = False


# A calm Islamabad day: every default is below every hazard threshold.
SLIDERS = (
    Slider("aqi", "Air quality index", "AQI", 0.0, 500.0, 5.0, 60.0),
    Slider("temperature_c", "Temperature", "°C", -10.0, 50.0, 0.5, 22.0),
    Slider("rain_probability_pct", "Rain probability", "%", 0.0, 100.0, 1.0, 10.0),
    Slider("uv_index", "UV index", "", 0.0, 15.0, 0.5, 3.0),
    Slider("wind_speed", "Wind speed", "m/s", 0.0, 35.0, 0.5, 2.0),
    Slider("precipitation_mm", "Rain amount", "mm/h", 0.0, 40.0, 0.1, 0.0, True),
    Slider("humidity_pct", "Humidity", "%", 0.0, 100.0, 1.0, 50.0, True),
    Slider("wind_direction", "Wind direction", "°", 0.0, 359.0, 1.0, 270.0, True),
)
SLIDER_BY_KEY = {s.key: s for s in SLIDERS}

PRESETS = {
    "Calm day": {"aqi": 60, "temperature_c": 22, "rain_probability_pct": 10, "uv_index": 3, "wind_speed": 2,
                 "precipitation_mm": 0.0, "humidity_pct": 50},
    "Smog episode": {"aqi": 320, "temperature_c": 12, "rain_probability_pct": 5, "uv_index": 2, "wind_speed": 0.8,
                     "precipitation_mm": 0.0, "humidity_pct": 70},
    "Heatwave": {"aqi": 130, "temperature_c": 45, "rain_probability_pct": 5, "uv_index": 11.5, "wind_speed": 3,
                 "precipitation_mm": 0.0, "humidity_pct": 40},
    "Cold snap": {"aqi": 90, "temperature_c": -4, "rain_probability_pct": 20, "uv_index": 1.5, "wind_speed": 6,
                  "precipitation_mm": 0.0, "humidity_pct": 60},
    "Cloudburst": {"aqi": 40, "temperature_c": 27, "rain_probability_pct": 95, "uv_index": 1, "wind_speed": 9,
                           "precipitation_mm": 30.0, "humidity_pct": 96},
    "Storm winds": {"aqi": 70, "temperature_c": 25, "rain_probability_pct": 60, "uv_index": 4, "wind_speed": 20,
                    "precipitation_mm": 3.0, "humidity_pct": 65},
}

# Used only when no committed forecast exists yet (a fresh clone before the first hourly run).
FALLBACK_BASELINE = {s.key: s.default for s in SLIDERS}


def base_forecast(outputs: dict) -> dict:
    """The latest real forecast, used for every metric the user did not override."""
    forecast = (outputs or {}).get("forecast") or {}
    base = dict(FALLBACK_BASELINE)
    base.update({k: float(v) for k, v in forecast.items() if k in base and v is not None})
    return base


def slider_defaults(outputs: dict) -> dict:
    """Slider starting values: the live forecast, clipped into each slider's range."""
    base = base_forecast(outputs)
    out = {}
    for spec in SLIDERS:
        value = min(max(float(base[spec.key]), spec.low), spec.high)
        out[spec.key] = round(round(value / spec.step) * spec.step, 4)
    return out


def preview_hazards(values: dict) -> list:
    """Deterministic rule engine on the slider values (instant, no LLM): list of Hazard."""
    return rules.evaluate_forecast(values)


def fingerprint(paths: Paths = Paths()) -> dict:
    """sha256 of every production artifact the simulator must not touch."""
    out = {}
    for path in (paths.outputs, paths.history, paths.db, paths.features):
        try:
            out[Path(path).name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            out[Path(path).name] = "missing"
    return out


def simulate(values: dict, client: Optional[GroqClient] = None, paths: Paths = Paths()) -> dict:
    """Run the full workflow once in dry-run mode on the supplied 24h forecast.

    ``values`` maps the eight raw metrics to numbers (missing ones are filled from the calm baseline).
    Returns the final graph state plus ``isolation`` (hashes before/after, ``untouched``), ``elapsed_s``
    and ``calls`` (the in-memory Groq call log of this simulation).
    """
    forecast = dict(FALLBACK_BASELINE)
    forecast.update({k: float(v) for k, v in values.items() if k in forecast})
    client = client or GroqClient()
    before = fingerprint(paths)
    started = time.perf_counter()
    state = run_pipeline(storage=None, client=client, mode="daily", dry_run=True,
                         now=pd.Timestamp.now(tz="UTC"), forecast_override=forecast)
    elapsed = time.perf_counter() - started
    after = fingerprint(paths)
    state["isolation"] = {"before": before, "after": after, "untouched": before == after,
                          "persisted": state.get("persisted", {})}
    state["elapsed_s"] = elapsed
    state["calls"] = client.frame()
    state["forecast_used"] = forecast
    return state


def summarise(state: dict) -> dict:
    """The few fields the UI needs, with safe defaults."""
    audit = state.get("alert_audit") or {}
    return {
        "hazards": state.get("hazards", []),
        "texts": state.get("alert", {}) or {},
        "source": state.get("alert_source", "none"),
        "reason": state.get("alert_reason", ""),
        "quality": state.get("alert_quality_score"),
        "audit": audit,
        "report": state.get("report", ""),
        "report_source": state.get("report_source", "none"),
        "errors": state.get("errors", []),
        "target_time": state.get("target_time"),
        "city": f"{config.CITY}, {config.COUNTRY}",
    }
