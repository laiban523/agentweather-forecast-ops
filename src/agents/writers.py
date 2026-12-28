"""Drafting of alerts and reports with Groq, audited and backed by hard-coded templates.

``produce_alert`` and ``produce_report`` never raise and never return empty text for a real
hazard: if Groq fails, returns malformed JSON, or the auditor rejects the draft, the plain-text
template from ``rules.py`` is published instead. The what-if simulator in the dashboard calls
``produce_alert`` directly (no storage, nothing logged).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from src import config
from src.agents import judge, rules
from src.agents.llm import DRAFT_MODEL, GroqClient

ALERT_SYSTEM = (
    f"You write official weather and air-quality alerts for {config.CITY}, {config.COUNTRY}. "
    "Rules: use ONLY the numbers in FACTS, exactly as written, and keep their units (never convert units "
    "and never invent a number, a date, a weekday or a hazard; name a day of the week only as given "
    "in FACTS). Mention every HAZARD listed. Plain text, no markdown, "
    "no emojis, no medical dosing. Reply with JSON only, with exactly three keys: "
    '"public", "sensitive_groups", "outdoor_workers". Each value is 2 to 3 short sentences of concrete '
    "advice for that audience (sensitive groups = children, the elderly, people with asthma or heart "
    "conditions; outdoor workers = construction, delivery, farm and street workers)."
)

REPORT_SYSTEM = (
    f"You are a weather news presenter for {config.CITY}, {config.COUNTRY}. Write a short news-style "
    "weather report from the FACTS only: one headline line, then two or three short paragraphs "
    "(under 170 words in total). Use ONLY the numbers in FACTS, exactly as written, with their units; "
    "never convert units and never invent numbers, dates, weekdays or hazards; name a day of the week "
    "only as given in FACTS. Plain text, no markdown, no emojis."
)


@dataclass
class AlertOutcome:
    texts: dict                         # published alert per audience ({} when no hazards)
    source: str                         # "llm" | "template" | "none"
    reason: str                         # why the template was used, if it was
    audit: Optional[dict]               # auditor result for the LLM draft (None if no LLM draft)
    quality_score: Optional[float]      # alert_quality_score of the LLM draft
    published_quality_score: Optional[float]
    draft_call_id: str = ""
    notes: list = field(default_factory=list)


def _facts_block(forecast: dict, hazards: list, target_time) -> str:
    if target_time is not None:
        local = pd.Timestamp(target_time)
        local = local.tz_localize("UTC") if local.tzinfo is None else local.tz_convert("UTC")
        day = f"{local + pd.Timedelta(hours=rules.PKT_OFFSET_H):%A}"
        when = f"{day} {rules.local_time_text(target_time)}"
    else:
        when = "24 hours ahead"
    lines = [f"City: {config.CITY}", f"Forecast valid for: {when}", "FACTS:"]
    lines += rules.facts_lines(forecast, hazards)
    if not hazards:
        lines.append("- no hazards are forecast")
    return "\n".join(lines)


def parse_alert_json(text: str) -> Optional[dict]:
    """Return ``{audience: text}`` if the reply holds all three non-empty audience messages."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except ValueError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    out = {}
    for audience in rules.AUDIENCES:
        value = data.get(audience)
        if not isinstance(value, str) or not value.strip():
            return None
        out[audience] = value.strip()
    return out


def produce_alert(client: GroqClient, forecast: dict, hazards: list, target_time=None,
                  allow_all_clear: bool = False) -> AlertOutcome:
    """Draft with Groq, audit, fall back to the template. ``allow_all_clear`` (dry runs) drafts an
    all-clear advisory when no hazard is triggered so the whole path can be exercised."""
    if not hazards and not allow_all_clear:
        return AlertOutcome({}, "none", "", None, None, None)

    prompt = _facts_block(forecast, hazards, target_time)
    if hazards:
        prompt += ("\nWrite the alert now. Severity words to use: "
                   + rules.SEVERITY_TITLE[rules.top_severity(hazards)] + ".")
    else:
        prompt += "\nNo hazard is active. Write a calm all-clear advisory for each audience."
    result = client.chat("alert_agent", DRAFT_MODEL, ALERT_SYSTEM, prompt, max_tokens=2000,
                         temperature=0.2, json_mode=True)

    def fallback(reason: str, audit=None, score=None) -> AlertOutcome:
        texts = rules.template_alert(forecast, hazards, target_time)
        published = None
        if texts:
            published = judge.audit_alert(texts, forecast, hazards, client=None, target_time=target_time).score
        return AlertOutcome(texts, "template", reason, audit, score, published, result.call_id, [reason])

    if not result.ok:
        return fallback(f"Groq {result.status}: {result.error[:160]}")
    parsed = parse_alert_json(result.text)
    if parsed is None:
        client.set_quality(result.call_id, 0.0)
        return fallback("Groq reply was not valid alert JSON", None, 0.0)

    audit = judge.audit_alert(parsed, forecast, hazards, client=client, target_time=target_time)
    client.set_quality(result.call_id, audit.score)
    if not hazards:                                       # all-clear drafts have no template to fall back to
        return AlertOutcome(parsed if audit.passed else {}, "llm" if audit.passed else "none",
                            "" if audit.passed else "auditor rejected the all-clear draft",
                            audit.to_dict(), audit.score, audit.score, result.call_id, audit.notes)
    if not audit.passed:
        return fallback("auditor rejected the Groq draft: " + "; ".join(audit.notes)[:360], audit.to_dict(), audit.score)
    return AlertOutcome(parsed, "llm", "", audit.to_dict(), audit.score, audit.score, result.call_id, audit.notes)


@dataclass
class ReportOutcome:
    text: str
    source: str                         # "llm" | "template"
    reason: str
    call_id: str = ""


def produce_report(client: GroqClient, forecast: dict, hazards: list, issue_time=None, target_time=None,
                   alert: Optional[dict] = None) -> ReportOutcome:
    prompt = _facts_block(forecast, hazards, target_time)
    if alert:
        prompt += "\nAn alert is in force; summarise its main advice in one sentence."
    prompt += "\nWrite the report now."
    result = client.chat("report_agent", DRAFT_MODEL, REPORT_SYSTEM, prompt, max_tokens=1500, temperature=0.3)
    template = rules.template_report(forecast, hazards, target_time, alert)
    if not result.ok:
        return ReportOutcome(template, "template", f"Groq {result.status}: {result.error[:160]}", result.call_id)
    check = judge.audit_report(result.text, forecast, hazards, target_time)
    if not check["passed"]:
        reason = ("report quoted numbers not in the forecast: " + ", ".join(check["ungrounded_numbers"][:5])
                  if check["ungrounded_numbers"] else "empty report")
        return ReportOutcome(template, "template", reason, result.call_id)
    return ReportOutcome(result.text.strip(), "llm", "", result.call_id)
