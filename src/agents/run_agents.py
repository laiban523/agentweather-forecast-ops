"""CLI for the agent workflow.

    python -m src.agents.run_agents --mode hourly   # Forecast -> Alert -> Drift (+ Report on a NEW alert)
    python -m src.agents.run_agents --mode daily    # same, and always writes the weather report
    python -m src.agents.run_agents --mode hourly --dry-run        # runs everything, writes nothing
    python -m src.agents.run_agents --mode hourly --local-only     # no Hopsworks at all
    python -m src.agents.run_agents --mode hourly --local-data            # tables local, registry on Hopsworks
    python -m src.agents.run_agents --mode hourly --no-llm         # templates only (no Groq calls)

Exit code 0 when a forecast was produced, 1 otherwise. When running in GitHub Actions the
result is also written to $GITHUB_OUTPUT (``retrain_triggered=true|false``) so the workflow can
decide whether to start the training pipeline.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from src.agents.graph import run_pipeline
from src.agents.llm import GroqClient
from src.utils.storage import Storage

logger = logging.getLogger("agentweather.agents")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AgentWeather agent workflow")
    p.add_argument("--mode", choices=["hourly", "daily"], required=True)
    p.add_argument("--dry-run", action="store_true", help="run everything but write nothing")
    p.add_argument("--local-only", action="store_true", help="never touch Hopsworks")
    p.add_argument("--local-data", action="store_true",
                   help="feature/log tables stay local (pushed by --mode sync); the registry stays on Hopsworks")
    p.add_argument("--no-llm", action="store_true", help="skip Groq; publish template text")
    p.add_argument("--summary-json", default="", help="also write the run summary to this path")
    return p


def summarise(state: dict) -> dict:
    audit = state.get("alert_audit") or {}
    return {
        "mode": state.get("mode"),
        "dry_run": bool(state.get("dry_run")),
        "issue_time": str(state.get("issue_time")),
        "target_time": str(state.get("target_time")),
        "forecast": {k: round(float(v), 2) for k, v in (state.get("forecast") or {}).items()},
        "models": {m: i.get("model") for m, i in (state.get("model_info") or {}).items()},
        "hazards": [f"{h['hazard_id']}:{h['severity']}" for h in state.get("hazards", [])],
        "new_alert": bool(state.get("is_new_alert")),
        "alert_source": state.get("alert_source"),
        "alert_quality_score": state.get("alert_quality_score"),
        "alert_audit_passed": audit.get("passed"),
        "drift": {k: v for k, v in (state.get("drift") or {}).items()
                  if k in ("drifted_data_metrics", "drifted_model_metrics", "retrain_reason", "skipped")},
        "retrain_triggered": bool(state.get("retrain_triggered")),
        "report_source": state.get("report_source"),
        "llm": state.get("llm"),
        "persisted": state.get("persisted"),
        "errors": state.get("errors", []),
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    storage = Storage(force_local=True if args.local_only else None,
                      local_data=True if args.local_data else None)
    client = GroqClient(enabled=not args.no_llm)
    state = run_pipeline(storage, client, mode=args.mode, dry_run=args.dry_run)
    summary = summarise(state)
    summary["storage_backend"] = storage.backend
    print(json.dumps(summary, indent=2, default=str))

    if args.summary_json:
        Path(args.summary_json).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    github_output = os.getenv("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"retrain_triggered={'true' if summary['retrain_triggered'] else 'false'}\n")
            fh.write(f"new_alert={'true' if summary['new_alert'] else 'false'}\n")
    return 0 if state.get("forecast") else 1


if __name__ == "__main__":
    sys.exit(main())
