"""Groq client with bounded retries and a full call log.

Every attempt (success or failure) is recorded as one ``agent_call_log`` row with the prompt,
response, latency, status and error, so the dashboard and the report can show LLM reliability.
The client never raises: a failed call returns ``LLMResult(ok=False, ...)`` and the caller
falls back to a template.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from src.utils.storage import new_id

logger = logging.getLogger("agentweather.llm")

DRAFT_MODEL = os.getenv("GROQ_DRAFT_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-20b")

DEFAULT_TIMEOUT_S = 20.0
MAX_ATTEMPTS = 3                  # first try + 2 retries
BACKOFF_S = (1.0, 2.0)
MAX_RETRY_AFTER_S = 8.0           # never sleep longer than this for a 429

# status strings written to agent_call_log.status
OK = "success"
TIMEOUT = "timeout"
RATE_LIMITED = "rate_limited"
CONNECTION = "connection_error"
SERVER = "server_error"
API_ERROR = "api_error"
EMPTY = "empty_response"
NO_KEY = "no_api_key"
NO_SDK = "sdk_missing"
DISABLED = "disabled"
RETRYABLE = {TIMEOUT, RATE_LIMITED, CONNECTION, SERVER}


@dataclass
class LLMResult:
    ok: bool
    text: str
    status: str
    latency_ms: float
    error: str = ""
    call_id: str = ""
    model: str = ""
    attempts: int = 0


def classify_exception(exc: BaseException) -> str:
    """Map any SDK / transport exception to a status string (by class name and status code, so
    it works for the groq SDK, httpx and test doubles alike)."""
    name = type(exc).__name__.lower()
    code = getattr(exc, "status_code", None)
    if "timeout" in name or isinstance(exc, TimeoutError):
        return TIMEOUT
    if "ratelimit" in name or code == 429:
        return RATE_LIMITED
    if "connection" in name or isinstance(exc, ConnectionError):
        return CONNECTION
    if isinstance(code, int) and code >= 500:
        return SERVER
    return API_ERROR


def _retry_after(exc: BaseException) -> Optional[float]:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    try:
        value = headers.get("retry-after") if headers is not None else None
        return float(value) if value is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def groq_transport(api_key: str) -> Callable:
    """Default transport: one chat completion through the groq SDK."""
    from groq import Groq

    client = Groq(api_key=api_key, max_retries=0)      # we own the retry policy

    def call(model: str, messages: list, max_tokens: int, temperature: float, timeout: float, json_mode: bool) -> str:
        kwargs = {"model": model, "messages": messages, "max_tokens": max_tokens,
                  "temperature": temperature, "timeout": timeout}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if model.startswith("openai/gpt-oss"):
            # reasoning models: keep thinking short so it cannot eat the whole token budget
            kwargs["reasoning_effort"] = "low"
            kwargs["include_reasoning"] = False
        response = client.chat.completions.create(**kwargs)
        return (response.choices[0].message.content or "") if response.choices else ""

    return call


@dataclass
class GroqClient:
    """``transport(model, messages, max_tokens, temperature, timeout, json_mode) -> str`` may be
    injected (tests); by default the groq SDK is used when GROQ_API_KEY is set."""

    api_key: Optional[str] = None
    transport: Optional[Callable] = None
    enabled: bool = True
    sleep: Callable[[float], None] = time.sleep
    timeout_s: float = DEFAULT_TIMEOUT_S
    calls: list = field(default_factory=list)       # agent_call_log rows recorded this run

    def __post_init__(self) -> None:
        if self.api_key is None:
            self.api_key = os.getenv("GROQ_API_KEY", "").strip() or None
        self._transport_error: Optional[str] = None
        if self.transport is None and self.enabled and self.api_key:
            try:
                self.transport = groq_transport(self.api_key)
            except Exception as exc:                  # SDK missing or broken
                self._transport_error = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------ public
    def chat(self, agent: str, model: str, system: str, user: str, *, max_tokens: int = 700,
             temperature: float = 0.2, json_mode: bool = False) -> LLMResult:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = json.dumps(messages, ensure_ascii=False)

        if not self.enabled:
            return self._record(agent, model, prompt, "", DISABLED, 0.0, "LLM calls disabled (--no-llm)", 0)
        if self.transport is None:
            status = NO_SDK if self._transport_error else NO_KEY
            return self._record(agent, model, prompt, "", status, 0.0,
                                self._transport_error or "GROQ_API_KEY is not set", 0)

        result: Optional[LLMResult] = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            started = time.perf_counter()
            try:
                text = (self.transport(model, messages, max_tokens, temperature, self.timeout_s, json_mode) or "").strip()
                latency = (time.perf_counter() - started) * 1000.0
                if not text:
                    result = self._record(agent, model, prompt, "", EMPTY, latency, "empty completion", attempt)
                    break                                   # an empty answer will not improve on retry
                return self._record(agent, model, prompt, text, OK, latency, "", attempt)
            except Exception as exc:                         # never let the LLM take the pipeline down
                latency = (time.perf_counter() - started) * 1000.0
                status = classify_exception(exc)
                result = self._record(agent, model, prompt, "", status, latency,
                                      f"{type(exc).__name__}: {str(exc)[:300]}", attempt)
                if status not in RETRYABLE or attempt == MAX_ATTEMPTS:
                    break
                wait = BACKOFF_S[min(attempt - 1, len(BACKOFF_S) - 1)]
                if status == RATE_LIMITED:
                    wait = min(_retry_after(exc) or wait, MAX_RETRY_AFTER_S)
                logger.warning("%s %s on attempt %d, retrying in %.1fs", model, status, attempt, wait)
                self.sleep(wait)
        return result

    def set_quality(self, call_id: str, score: float) -> None:
        """Attach the auditor's alert_quality_score to the call that produced the alert."""
        for row in self.calls:
            if row["call_id"] == call_id:
                row["alert_quality_score"] = float(score)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.calls)

    def stats(self) -> dict:
        total = len(self.calls)
        failed = [c for c in self.calls if c["status"] != OK]
        return {"calls": total, "failed": len(failed),
                "failures": sorted({c["status"] for c in failed})}

    # ------------------------------------------------------------------ internals
    def _record(self, agent, model, prompt, response, status, latency_ms, error, attempt) -> LLMResult:
        call_id = new_id()
        self.calls.append({
            "call_id": call_id,
            "timestamp": pd.Timestamp.now(tz="UTC"),
            "agent": agent,
            "model": model,
            "prompt": prompt,
            "response": response,
            "latency_ms": round(float(latency_ms), 1),
            "status": status,
            "error": (f"attempt {attempt}: {error}" if error and attempt else error),
            "alert_quality_score": None,
        })
        return LLMResult(ok=status == OK, text=response, status=status, latency_ms=float(latency_ms),
                         error=error, call_id=call_id, model=model, attempts=attempt)
