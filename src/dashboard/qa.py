"""Forecast Q&A chatbot, grounded strictly in the committed artifacts.

The model sees one compact CONTEXT block (latest forecast, hazards, alert, report, data quality,
EDA facts, drift) and may only use numbers and weekdays found in it. Its answer then passes the same
deterministic grounding check the alert auditor uses; an answer that quotes a number that is not in
the context, names the wrong weekday, or arrives while Groq is failing is replaced by a rule-based
answer built from the same artifacts. Nothing is written anywhere.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from src import config
from src.agents import judge, rules
from src.agents.llm import DRAFT_MODEL, GroqClient
from src.dashboard.data import METRIC_INFO, METRICS, aqi_category, fmt_value, pkt

QA_SYSTEM = (
    f"You answer questions about the 24-hour weather and air-quality forecast for {config.CITY}, "
    f"{config.COUNTRY}. Use ONLY the CONTEXT. Copy numbers exactly as written and keep their units; never "
    "convert units, never invent a number, a date or a weekday, and never guess. If the CONTEXT does not "
    "contain the answer, say you do not have that information. Plain text, at most 110 words, no markdown, "
    "no medical dosing."
)


def _forecast_lines(cards: list) -> list:
    lines = []
    for card in cards:
        if card["forecast"] is None:
            continue
        line = f"- {card['label']}: forecast {fmt_value(card['metric'], card['forecast'])}"
        if card["current"] is not None:
            line += f" (now {fmt_value(card['metric'], card['current'])})"
        if card["severity"]:
            line += f" [hazard: {card['severity']}]"
        lines.append(line)
    return lines


def _eda_lines(eda: dict) -> list:
    lines = []
    for metric in METRICS:
        stats = ((eda or {}).get("metrics") or {}).get(metric)
        if not stats or metric == "wind_direction":
            continue
        info = METRIC_INFO[metric]
        unit = f" {info.unit}" if info.unit else ""
        lines.append(f"- {info.label} over the past year: mean {stats['mean']:.{info.decimals}f}{unit}, "
                     f"typical range {stats['p05']:.{info.decimals}f} to {stats['p95']:.{info.decimals}f}{unit}, "
                     f"daily peak at {int(stats['diurnal_peak_hour_utc']):02d}:00 UTC")
    return lines


def build_context(outputs: dict, cards: list, quality: dict, eda: dict) -> str:
    """The grounding text handed to the model (and used by the fallback)."""
    target = pd.to_datetime(outputs.get("target_time"), utc=True, errors="coerce")
    issue = pd.to_datetime(outputs.get("issue_time"), utc=True, errors="coerce")
    lines = [f"CONTEXT for {config.CITY}, {config.COUNTRY}"]
    if pd.notna(target):
        lines.append(f"Forecast issued {pkt(issue)}; valid for {target:%A} {pkt(target)} (24 hours ahead).")
    lines += _forecast_lines(cards) or ["- no forecast is available yet"]
    hazards = outputs.get("hazards") or []
    if hazards:
        for h in hazards:
            lines.append(f"- HAZARD {h.get('label')} ({h.get('severity')}): {h.get('value'):.0f} {h.get('unit')} "
                         f"vs threshold {h.get('threshold'):g}")
    else:
        lines.append("- no hazards are forecast")
    alert = outputs.get("alert") or {}
    public = (alert.get("texts") or {}).get("public")
    if public:
        lines.append(f"Latest public alert: {public}")
    if quality.get("latest") is not None:
        lines.append(f"Data quality score of the newest hour: {quality['latest']:.0f} out of 100.")
    lines += _eda_lines(eda)
    return "\n".join(lines)


_TOPICS = (
    ("aqi", ("air", "aqi", "smog", "pollution", "mask", "breath")),
    ("temperature_c", ("temperature", "hot", "cold", "warm", "heat", "freez", "degree", "cool")),
    ("rain", ("rain", "precip", "umbrella", "wet", "shower", "monsoon")),
    ("humidity_pct", ("humid", "muggy", "dry")),
    ("uv_index", ("uv", "sun", "burn")),
    ("wind", ("wind", "breez", "gust", "storm")),
    ("alert", ("alert", "hazard", "warning", "danger", "safe", "outdoor", "advis")),
    ("model", ("model", "accura", "trust", "rmse", "reliab", "predict")),
    ("quality", ("quality score", "data quality", "missing", "imput", "fallback")),
)


def _topic(question: str) -> str:
    low = question.lower()
    for topic, words in _TOPICS:
        if any(w in low for w in words):
            return topic
    return "summary"


def deterministic_answer(question: str, outputs: dict, cards: list, quality: dict) -> str:
    """Rule-based answer from the same artifacts, used whenever Groq is unavailable or untrusted."""
    by_metric = {c["metric"]: c for c in cards if c["forecast"] is not None}
    forecast = outputs.get("forecast") or {}
    if not by_metric:
        return "There is no forecast available yet. The first hourly run has not completed."
    target = pd.to_datetime(outputs.get("target_time"), utc=True, errors="coerce")
    when = f" for {pkt(target)}" if pd.notna(target) else ""
    topic = _topic(question)

    def line(metric: str, extra: str = "") -> str:
        card = by_metric.get(metric)
        if card is None:
            return f"No {METRIC_INFO[metric].label.lower()} forecast is available."
        text = f"{card['label']}{when}: {fmt_value(metric, card['forecast'])}."
        if card["current"] is not None:
            text += f" It is {fmt_value(metric, card['current'])} now."
        return (text + (" " + extra if extra else "")).strip()

    hazards = [rules.Hazard(**h) for h in (outputs.get("hazards") or [])]
    if topic == "aqi":
        card = by_metric.get("aqi")
        category = ""
        if card:
            category = f"That is in the '{aqi_category(card['forecast'])[0]}' band."
        return line("aqi", category)
    if topic == "temperature_c":
        return line("temperature_c")
    if topic == "rain":
        return line("rain_probability_pct") + " " + line("precipitation_mm")
    if topic == "humidity_pct":
        return line("humidity_pct")
    if topic == "uv_index":
        return line("uv_index")
    if topic == "wind":
        return line("wind_speed") + " " + line("wind_direction")
    if topic == "alert":
        if not hazards:
            return f"No weather or air-quality hazards are forecast{when}."
        return rules.template_alert(forecast, hazards, target if pd.notna(target) else None)["public"]
    if topic == "model":
        parts = [f"{c['label']}: {c['model']} v{c['version']}, validation RMSE {c['val_rmse']:.2f}"
                 for c in cards if c["model"] != "—" and c["val_rmse"] is not None]
        return "Champion models in use. " + "; ".join(parts[:8]) + "."
    if topic == "quality":
        latest = quality.get("latest")
        return ("The newest hour has no data quality score yet." if latest is None
                else f"The newest hour has a data quality score of {latest:.0f} out of 100.")
    return rules.template_report(forecast, hazards, target if pd.notna(target) else None)


def answer_question(question: str, outputs: dict, cards: list, quality: dict, eda: dict,
                    client: Optional[GroqClient] = None) -> dict:
    """``{"answer", "source": "llm"|"fallback", "reason", "status", "latency_ms"}``. Never raises."""
    question = (question or "").strip()[:500]
    if not question:
        return {"answer": "Ask me something about today's forecast.", "source": "fallback", "reason": "empty",
                "status": "none", "latency_ms": 0.0}
    fallback = deterministic_answer(question, outputs, cards, quality)
    client = client or GroqClient(enabled=False)
    context = build_context(outputs, cards, quality, eda)
    try:
        result = client.chat("qa_agent", DRAFT_MODEL, QA_SYSTEM, f"{context}\n\nQUESTION: {question}",
                             max_tokens=900, temperature=0.2)
    except Exception as exc:                                    # noqa: BLE001 - the client never raises, but be safe
        return {"answer": fallback, "source": "fallback", "reason": f"{type(exc).__name__}", "status": "error",
                "latency_ms": 0.0}
    if not result.ok:
        return {"answer": fallback, "source": "fallback", "reason": f"Groq {result.status}",
                "status": result.status, "latency_ms": result.latency_ms}
    allowed = [value for _, value in judge.extract_numbers(context)]
    allowed += [float(config.HORIZON_HOURS)]
    bad = [t for t, v in judge.extract_numbers(result.text) if not judge.is_grounded(t, v, allowed)]
    target = pd.to_datetime(outputs.get("target_time"), utc=True, errors="coerce")
    bad += [f"weekday:{d}" for d in judge.ungrounded_weekdays(result.text, target if pd.notna(target) else None)]
    if bad:
        return {"answer": fallback, "source": "fallback", "reason": "answer quoted ungrounded values: "
                + ", ".join(bad[:4]), "status": "ungrounded", "latency_ms": result.latency_ms}
    return {"answer": result.text.strip(), "source": "llm", "reason": "", "status": "success",
            "latency_ms": result.latency_ms}


SUGGESTED_QUESTIONS = (
    "Is it safe to exercise outside tomorrow?",
    "Will I need an umbrella?",
    "How is the air quality going to be?",
    "How trustworthy are today's forecasts?",
)
