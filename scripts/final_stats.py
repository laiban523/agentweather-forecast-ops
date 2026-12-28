"""Print the live-run numbers for the technical report (run once, on Jan 9, after disabling the workflows).

    python scripts/final_stats.py

Reads only the committed files under data/ and models/. Nothing is written.
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dashboard import data as D  # noqa: E402


def bot_commits() -> dict:
    """Count commits by the Actions bot (hourly data commits and training commits)."""
    try:
        out = subprocess.run(["git", "log", "--format=%an|%s"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {}
    bots = [line for line in out if line.lower().startswith(("github-actions", "github actions"))]
    return {"bot_commits": len(bots), "all_commits": len(out)}


def main() -> None:
    paths = D.Paths()
    ops = D.ops_summary(paths)
    versions = D.model_versions(paths)
    print("=" * 64)
    print("AgentWeather final live statistics (copy into report/TECHNICAL_REPORT.md)")
    print("=" * 64)
    print(f"Live window:                {ops['first_forecast']}  ->  {ops['last_forecast']}")
    print(f"Hourly forecast runs:       {ops['hourly_forecast_runs']}")
    print(f"Live feature rows:          {ops['live_feature_rows']}  (mean data quality {ops['live_mean_data_quality']}, "
          f"hours below 100: {ops['live_hours_below_100']})")
    print(f"Alerts fired:               {ops['alerts_fired']}  (Groq {ops['alerts_from_llm']}, template {ops['alerts_from_template']})")
    print(f"Reports written:            {ops['reports_written']}  (template {ops['reports_from_template']})")
    print(f"Alert quality score:        mean {ops['alert_quality_mean']}  min {ops['alert_quality_min']}  n={ops['alert_quality_n']}")
    print(f"Groq calls:                 {ops['llm_calls']}  failed {ops['llm_failed']}  "
          f"failure/fallback rate {ops['llm_failure_rate_pct']}%  by status {ops['llm_by_status']}")
    print(f"Groq latency:               mean {ops['llm_mean_latency_ms']} ms  p95 {ops['llm_p95_latency_ms']} ms")
    print(f"Drift events:               {ops['drift_events']}  (data {ops['data_drift_events']}, model {ops['model_drift_events']})")
    print(f"Drift by metric:            {ops['drift_by_metric']}")
    print(f"Retrains triggered:         {ops['retrains_triggered']}")
    print(f"Matured live forecasts:     {ops['matured_forecasts']}")
    for row in ops["live_skill"]:
        print(f"  live skill {row}")
    print("\nModel registry (champion per metric):")
    for metric, info in ops["model_registry"].items():
        print(f"  {metric:22s} v{info['champion_version']}  {info['champion_family']:14s} val RMSE {info['champion_val_rmse']:.4f}"
              f"  ({info['versions']} version(s))")
    if not versions.empty:
        print("\nAll registered versions:")
        print(versions.to_string(index=False))
    print("\nGit:", json.dumps(bot_commits()))


if __name__ == "__main__":
    main()
