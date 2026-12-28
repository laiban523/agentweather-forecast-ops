"""AgentWeather ingestion: hourly job and historical backfill (Islamabad, Pakistan).

Usage (from the repo root)::

    uv run python -m src.ingestion.ingest --mode backfill --days 365
    uv run python -m src.ingestion.ingest --mode hourly
    uv run python -m src.ingestion.ingest --mode sync        # push local backlog to Hopsworks

Flags: --local-only (skip Hopsworks), --no-secondary (Open-Meteo only),
       --lookback-days N (hourly history window, default 7), --upsert-hours N (default 48).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Optional

import pandas as pd

from src import config
from src.ingestion import sources
from src.ingestion.processing import run_pipeline
from src.ingestion.sources import SourceError
from src.utils.storage import Storage

logger = logging.getLogger("agentweather.ingest")


def _utc_now() -> pd.Timestamp:
    """Current UTC time floored to the hour (patched in tests)."""
    return pd.Timestamp.now(tz="UTC").floor("h")


def _cut_future(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Forecast endpoints return hours after 'now'; they are not observations."""
    return df[df.index <= now]


def _join(weather: Optional[pd.DataFrame], air: Optional[pd.DataFrame]) -> pd.DataFrame:
    frames = [f for f in (weather, air) if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
    merged = frames[0]
    for other in frames[1:]:
        merged = merged.join(other, how="outer")
    return merged


def _load_stored_raw(storage: Storage, since: pd.Timestamp) -> Optional[pd.DataFrame]:
    stored = storage.read_features(start=since)
    if stored.empty:
        return None
    cols = [c for c in config.RAW_METRICS if c in stored.columns]
    return stored.set_index("timestamp")[cols]


# --------------------------------------------------------------------------- hourly
def run_hourly(
    storage: Storage,
    lookback_days: int = 7,
    upsert_hours: int = 48,
    use_secondary: bool = True,
) -> dict:
    """Fetch latest data, fuse, impute, engineer features, upsert the newest rows.

    Self-healing: each source can fail independently. Missing values fall back to
    secondary sources, then to stored history, then to imputation. The run only
    fails if there is nothing at all to build a row from.
    """
    now = _utc_now()
    errors: list = []

    def attempt(label: str, fn):
        try:
            return fn()
        except SourceError as exc:
            errors.append(f"{label}: {exc}")
            logger.warning("%s failed: %s", label, exc)
            return None

    weather = attempt("open-meteo weather", lambda: sources.fetch_open_meteo_weather_live(lookback_days))
    air = attempt("open-meteo air quality", lambda: sources.fetch_open_meteo_aq_live(lookback_days))
    primary = _cut_future(_join(weather, air), now)

    secondaries: list = []
    if use_secondary:
        secondaries, secondary_errors = sources.fetch_secondary_live(
            os.getenv("OPENWEATHER_API_KEY"), os.getenv("AQICN_API_KEY")
        )
        errors.extend(secondary_errors)
        secondaries = [_cut_future(s, now) for s in secondaries]

    stored = _load_stored_raw(storage, now - pd.Timedelta(days=lookback_days))
    if primary.empty and not secondaries and stored is None:
        raise SourceError("no data from any source and nothing stored: " + "; ".join(errors))
    if primary.empty:
        primary = pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))

    frame, status, report = run_pipeline(primary, secondaries, stored=stored, end=now)

    # Upsert only the newest rows (late data + targets that just became known), and
    # skip rows that consist purely of re-used stored values (would overwrite their
    # original quality score).
    window_start = now - pd.Timedelta(hours=upsert_hours - 1)
    fresh_rows = (status != "stored").any(axis=1).reindex(pd.DatetimeIndex(frame["timestamp"])).to_numpy()
    out = frame[(frame["timestamp"] >= window_start) & fresh_rows]
    write = storage.write_features(out)

    summary = {
        "mode": "hourly",
        "now_utc": now.isoformat(),
        "rows_written": write["rows"],
        "newest_timestamp": report["newest_timestamp"],
        "newest_quality_score": float(frame["data_quality_score"].iloc[-1]) if len(frame) else None,
        "mean_quality_written": float(out["data_quality_score"].mean()) if len(out) else None,
        "source_errors": errors,
        "backend": storage.backend,
        "pipeline": report,
    }
    return summary


# --------------------------------------------------------------------------- backfill
def run_backfill(
    storage: Storage,
    days: int = 365,
    use_secondary: bool = True,
    end: Optional[pd.Timestamp] = None,
) -> dict:
    """Build training data for the past ``days`` days (same pipeline as hourly)."""
    end = (end or _utc_now()).floor("h")
    start = end - pd.Timedelta(days=days)
    hist_end = (end - pd.Timedelta(days=1)).date()  # history APIs lag ~1 day; top up below
    logger.info("Backfill %s .. %s (%d days)", start.isoformat(), end.isoformat(), days)

    weather = sources.fetch_open_meteo_weather_history(start.date(), hist_end)
    air = sources.fetch_open_meteo_aq_history(start.date(), hist_end)
    errors: list = []

    # Top up the most recent days from the live endpoints (priority stays with history).
    try:
        weather = weather.combine_first(sources.fetch_open_meteo_weather_live(7))
    except SourceError as exc:
        errors.append(f"weather top-up: {exc}")
    try:
        air = air.combine_first(sources.fetch_open_meteo_aq_live(7))
    except SourceError as exc:
        errors.append(f"air-quality top-up: {exc}")

    primary = _cut_future(_join(weather, air), end)
    primary = primary[primary.index >= start]

    secondaries: list = []
    ow_key = os.getenv("OPENWEATHER_API_KEY")
    if use_secondary and ow_key:
        history = sources.fetch_openweather_air_history(ow_key, start, end)
        if not history.empty:
            secondaries.append(history)

    frame, status, report = run_pipeline(primary, secondaries, end=end)
    write = storage.write_features(frame)
    return {
        "mode": "backfill",
        "days": days,
        "start_utc": start.isoformat(),
        "end_utc": end.isoformat(),
        "rows_written": write["rows"],
        "rows_with_target": int(frame["has_target"].sum()),
        "live_rows_without_target": report["live_rows_without_target"],
        "mean_quality": report["mean_quality"],
        "source_errors": errors,
        "backend": storage.backend,
        "pipeline": report,
    }


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AgentWeather ingestion (Islamabad, Pakistan)")
    parser.add_argument("--mode", choices=["backfill", "hourly", "sync"], required=True)
    parser.add_argument("--days", type=int, default=365, help="backfill window in days")
    parser.add_argument("--lookback-days", type=int, default=7, help="hourly: history window (max 92)")
    parser.add_argument("--upsert-hours", type=int, default=48, help="hourly: newest rows to upsert")
    parser.add_argument("--local-only", action="store_true", help="skip Hopsworks, use local storage")
    parser.add_argument("--no-secondary", action="store_true", help="Open-Meteo only")
    return parser


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    storage = Storage(force_local=True if args.local_only else None)
    try:
        if args.mode == "backfill":
            summary = run_backfill(storage, days=args.days, use_secondary=not args.no_secondary)
        elif args.mode == "hourly":
            summary = run_hourly(
                storage,
                lookback_days=args.lookback_days,
                upsert_hours=args.upsert_hours,
                use_secondary=not args.no_secondary,
            )
        else:
            summary = {"mode": "sync", **storage.sync_to_hopsworks(), "backend": storage.backend}
    except SourceError as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1
    summary["storage"] = storage.status()
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
