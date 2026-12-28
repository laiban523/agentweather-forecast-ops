"""LLM-as-a-Judge alert quality auditor.

Two layers, so a weak or unavailable judge model can never wave through a hallucination:

1. Deterministic grounding check (code, no LLM). Every number quoted in an alert must equal a
   forecast value, a derived value (heat index) or a triggered rule threshold, at the precision
   the alert writes it. Every triggered hazard must be mentioned. All three audiences must be
   present. Numbers the alert invents, or hazards it leaves out, fail the audit.
2. A small LLM (openai/gpt-oss-20b) scores clarity, tone and actionability (0-100). It adds
   to the score but can never override layer 1. If the judge call fails the alert is still
   audited deterministically and the result is flagged ``llm_judge="unavailable"``.

``alert_quality_score`` (0-100) = 85% grounding/coverage + 15% LLM judgement (all of it from
grounding/coverage when the LLM judge is unavailable). An invented number caps the score at 60. ``passed`` is True only when no number
is invented, every hazard and audience is covered, and the score reaches ``PASS_SCORE``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src.agents import rules
from src.agents.llm import JUDGE_MODEL, GroqClient

PASS_SCORE = 80.0
HALLUCINATION_CAP = 60.0
W_GROUNDING, W_HAZARDS, W_AUDIENCES, W_LLM = 55.0, 20.0, 10.0, 15.0     # sums to 100

HAZARD_KEYWORDS = {
    "air_quality": ("air quality", "aqi", "pollution", "polluted", "smog", "haze", "particulate", "pm2", "air is", "the air", "air can", "poor air", "unhealthy air", "breath", "respirat", "outdoor air"),
    "heat": ("heat", "hot", "temperature", "warm", "sweltering", "scorch"),
    "cold": ("cold", "freez", "frost", "temperature", "chill", "icy"),
    "heavy_rain": ("rain", "precipitation", "downpour", "wet", "flood", "storm", "shower"),
    "rain_likely": ("rain", "precipitation", "umbrella", "shower"),
    "high_humidity": ("humid", "muggy"),
    "low_humidity": ("dry", "humidity"),
    "uv": ("uv", "sun", "ultraviolet", "radiation"),
    "wind": ("wind", "gust", "breeze", "gale", "storm", "blow"),
}

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}\b")
_CODE = re.compile(r"\b[A-Za-z]+\d+[A-Za-z0-9]*\b")           # N95, PM2, KN95 ...
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


_WEEKDAY = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.IGNORECASE)


def allowed_weekdays(target_time) -> set:
    """Weekday names (lower case) a text may use for the forecast time: the local (PKT) day and the
    UTC day, which differ for late-evening UTC hours."""
    ts = pd.Timestamp(target_time)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    local = ts + pd.Timedelta(hours=rules.PKT_OFFSET_H)
    return {f"{ts:%A}".lower(), f"{local:%A}".lower()}


def ungrounded_weekdays(text: str, target_time) -> list:
    """Weekday names in the text that are not the forecast's day (an LLM that invents 'Friday' for a
    Tuesday forecast is hallucinating even though no number is wrong). Empty when the forecast time
    is unknown."""
    if target_time is None:
        return []
    allowed = allowed_weekdays(target_time)
    return sorted({w.lower() for w in _WEEKDAY.findall(text)} - allowed)


def _strip_non_claims(text: str) -> str:
    """Remove dates, clock times and product codes: they are not forecast claims."""
    text = _DATE.sub(" ", text)
    text = _CLOCK.sub(" ", text)
    return _CODE.sub(" ", text)


def extract_numbers(text: str) -> list:
    """(token, value) for every numeric claim in the text."""
    out = []
    for token in _NUMBER.findall(_strip_non_claims(text)):
        try:
            out.append((token, float(token)))
        except ValueError:
            continue
    return out


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def is_grounded(token: str, value: float, allowed: list) -> bool:
    """True when the number equals an allowed value rounded to the precision written."""
    d = _decimals(token)
    for a in allowed:
        if abs(round(a, d) - value) < 1e-9 or abs(a - value) < 1e-9:
            return True
        if d == 0 and abs(int(a) - value) < 1e-9:           # truncation is also a fair rounding
            return True
    return False


@dataclass
class AuditResult:
    score: float
    passed: bool
    grounding_score: float
    ungrounded_numbers: list
    numbers_checked: int
    missing_hazards: dict                    # audience -> [hazard_id]
    missing_audiences: list
    llm_judge: str                           # "ok" | "unavailable" | "skipped"
    llm_score: Optional[float]
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "alert_quality_score": round(self.score, 1), "passed": self.passed,
            "grounding_score": round(self.grounding_score, 1),
            "ungrounded_numbers": self.ungrounded_numbers, "numbers_checked": self.numbers_checked,
            "missing_hazards": self.missing_hazards, "missing_audiences": self.missing_audiences,
            "llm_judge": self.llm_judge, "llm_score": self.llm_score, "notes": self.notes,
        }


def _mentions(text: str, hazard_id: str) -> bool:
    low = text.lower()
    return any(k in low for k in HAZARD_KEYWORDS.get(hazard_id, (hazard_id,)))


def deterministic_audit(alert: dict, forecast: dict, hazards: list, target_time=None) -> dict:
    allowed = rules.grounding_numbers(forecast, hazards)
    bad, checked = [], 0
    missing_hazards, missing_audiences = {}, []
    for audience in rules.AUDIENCES:
        text = (alert.get(audience) or "").strip()
        if not text:
            missing_audiences.append(audience)
            continue
        for token, value in extract_numbers(text):
            checked += 1
            if not is_grounded(token, value, allowed):
                bad.append({"audience": audience, "number": token})
        for day in ungrounded_weekdays(text, target_time):
            checked += 1
            bad.append({"audience": audience, "number": f"weekday:{day}"})
        absent = [h.hazard_id for h in hazards if not _mentions(text, h.hazard_id)]
        if absent:
            missing_hazards[audience] = absent
    grounded = 100.0 if checked == 0 else 100.0 * (checked - len(bad)) / checked
    present = len(rules.AUDIENCES) - len(missing_audiences)
    pairs = max(1, len(hazards) * present)
    covered = pairs - sum(len(v) for v in missing_hazards.values())
    return {
        "grounding": grounded if present else 0.0,
        "hazard_coverage": 100.0 * covered / pairs if hazards else 100.0,
        "audience_coverage": 100.0 * present / len(rules.AUDIENCES),
        "ungrounded": bad, "checked": checked,
        "missing_hazards": missing_hazards, "missing_audiences": missing_audiences,
    }


JUDGE_SYSTEM = (
    "You are a strict quality auditor for public weather and air-quality alerts. You are given the "
    "forecast facts and an alert for three audiences. Score the alert from 0 to 100 for clarity, calm "
    "tone, and whether the advice is specific and actionable for each audience. Do NOT check numbers "
    "(another system does). Reply with JSON only: "
    '{"score": <0-100>, "issues": [<short strings>]}'
)


def _llm_judgement(client: GroqClient, alert: dict, forecast: dict, hazards: list) -> tuple:
    facts = "\n".join(rules.facts_lines(forecast, hazards))
    body = "\n".join(f"[{a}] {alert.get(a, '')}" for a in rules.AUDIENCES)
    result = client.chat("alert_judge", JUDGE_MODEL, JUDGE_SYSTEM,
                         f"FORECAST FACTS\n{facts}\n\nALERT\n{body}", max_tokens=1200,
                         temperature=0.0, json_mode=True)
    if not result.ok:
        return None, [], result.call_id
    try:
        data = json.loads(result.text)
        score = max(0.0, min(100.0, float(data["score"])))
        issues = [str(i)[:160] for i in data.get("issues", [])][:5]
        return score, issues, result.call_id
    except (ValueError, KeyError, TypeError):
        return None, ["judge returned malformed JSON"], result.call_id


def audit_alert(alert: dict, forecast: dict, hazards: list, client: Optional[GroqClient] = None,
                target_time=None) -> AuditResult:
    """Audit an alert (``{audience: text}``). Never raises."""
    det = deterministic_audit(alert, forecast, hazards, target_time)
    base = (W_GROUNDING * det["grounding"] + W_HAZARDS * det["hazard_coverage"]
            + W_AUDIENCES * det["audience_coverage"]) / 100.0           # 0-85 scale
    notes, llm_issues = [], []
    llm_score, llm_state = None, "skipped"
    if client is not None:
        llm_score, issues, _ = _llm_judgement(client, alert, forecast, hazards)
        llm_state = "ok" if llm_score is not None else "unavailable"
        llm_issues = issues
        if llm_score is None:
            notes.append("LLM judge unavailable: audited by the deterministic checks only")
    if llm_score is not None:
        score = base + W_LLM * llm_score / 100.0
    else:
        score = base * 100.0 / (100.0 - W_LLM)                           # rescale 0-85 -> 0-100
    if det["ungrounded"]:
        score = min(score, HALLUCINATION_CAP)             # an invented number is a failure whatever else is right
        notes.append("numbers not in the forecast or rules: "
                     + ", ".join(f"{b['number']} ({b['audience']})" for b in det["ungrounded"][:6]))
    if det["missing_audiences"]:
        notes.append("missing audiences: " + ", ".join(det["missing_audiences"]))
    for audience, ids in det["missing_hazards"].items():
        notes.append(f"{audience} does not mention: {', '.join(ids)}")
    notes += llm_issues
    passed = (not det["ungrounded"] and not det["missing_audiences"] and not det["missing_hazards"]
              and score >= PASS_SCORE)
    return AuditResult(score=min(100.0, max(0.0, score)), passed=passed, grounding_score=det["grounding"],
                       ungrounded_numbers=det["ungrounded"], numbers_checked=det["checked"],
                       missing_hazards=det["missing_hazards"], missing_audiences=det["missing_audiences"],
                       llm_judge=llm_state, llm_score=llm_score, notes=notes)


def audit_report(text: str, forecast: dict, hazards: list, target_time=None) -> dict:
    """Light grounding check for the news-style report (numbers and weekday names)."""
    allowed = rules.grounding_numbers(forecast, hazards)
    bad = [t for t, v in extract_numbers(text) if not is_grounded(t, v, allowed)]
    bad += [f"weekday:{d}" for d in ungrounded_weekdays(text, target_time)]
    return {"ungrounded_numbers": bad, "passed": not bad and bool(text.strip())}
