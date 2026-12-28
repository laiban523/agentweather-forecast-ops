"""Time alignment, multi-source fusion, imputation, data-quality scoring and
leakage-free feature engineering for AgentWeather.

Documented strategies
---------------------
Alignment   : every timestamp is converted to UTC and floored to the hour; duplicate
              hours are averaged (wind direction with a circular mean); the index is
              made fully hourly so ``shift(-24)`` is exactly 24 hours.
Fusion      : source priority per metric. Open-Meteo first, then secondary sources
              (AQICN, OpenWeather) in the order given, then stored history.
Imputation  : (1) gaps <= 3h: linear interpolation (wind direction through its
              sin/cos components); (2) longer gaps: same hour of the previous 1..7
              days; (3) missing precipitation_mm: 0.0. Only past data is ever used.
Quality     : data_quality_score = 100 * mean credit over the 8 metrics, where credit
              depends on where each value came from (see config.QUALITY_CREDIT).
Leakage     : features at hour t use data up to and including t only. Targets are the
              metric values at t+24h. The newest 24 rows have no target (has_target
              is False) and are used for live forecasting only.
"""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src import config
from src.config import RAW_METRICS, TARGET_COLUMNS

logger = logging.getLogger(__name__)

IMPUTED_STATUSES = ("interp", "seasonal", "default")


# --------------------------------------------------------------------------- alignment
def empty_frame() -> pd.DataFrame:
    """Empty hourly UTC frame (used when a source returns nothing)."""
    return pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))


def align_to_utc_hour(df: pd.DataFrame, time_col: str = "timestamp") -> pd.DataFrame:
    """Convert timestamps to UTC, floor to the hour, merge duplicate hours.

    Returns a frame indexed by hourly UTC ``timestamp`` with numeric columns only.
    """
    if df is None or df.empty:
        return empty_frame()
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True, errors="coerce").dt.floor("h")
    out = out.dropna(subset=[time_col])
    value_cols = [c for c in out.columns if c != time_col]
    out[value_cols] = out[value_cols].apply(pd.to_numeric, errors="coerce")

    circular = "wind_direction" in value_cols
    if circular:
        radians = np.deg2rad(out["wind_direction"])
        out["_wd_sin"] = np.sin(radians)
        out["_wd_cos"] = np.cos(radians)
        value_cols = [c for c in value_cols if c != "wind_direction"] + ["_wd_sin", "_wd_cos"]

    grouped = out.groupby(time_col)[value_cols].mean().sort_index()
    if circular:
        sin, cos = grouped.pop("_wd_sin"), grouped.pop("_wd_cos")
        grouped["wind_direction"] = (np.rad2deg(np.arctan2(sin, cos)) % 360).where(sin.notna() & cos.notna())
    grouped.index.name = "timestamp"
    return grouped


# --------------------------------------------------------------------------- fusion
def fuse_sources(
    primary: pd.DataFrame,
    secondaries: Sequence[pd.DataFrame] = (),
    stored: Optional[pd.DataFrame] = None,
) -> tuple:
    """Fuse sources into one value per (hour, metric) using source priority.

    Priority: ``primary`` > ``secondaries`` (in the given order) > ``stored``.
    Returns (values, status) where status holds 'primary' / 'secondary' / 'stored'
    / 'missing' for every cell.
    """
    index = primary.index
    for extra in list(secondaries) + ([stored] if stored is not None else []):
        index = index.union(extra.index)
    index = index.sort_values()
    index.name = "timestamp"

    values, statuses = {}, {}
    for metric in RAW_METRICS:
        series = primary[metric].reindex(index) if metric in primary else pd.Series(np.nan, index=index)
        status = pd.Series(np.where(series.notna(), "primary", "missing"), index=index, dtype=object)
        layers = [(s, "secondary") for s in secondaries] + ([(stored, "stored")] if stored is not None else [])
        for frame, label in layers:
            if metric not in frame:
                continue
            candidate = frame[metric].reindex(index)
            fill = series.isna() & candidate.notna()
            series = series.where(~fill, candidate)
            status = status.mask(fill, label)
        values[metric], statuses[metric] = series.astype(float), status
    return pd.DataFrame(values, index=index), pd.DataFrame(statuses, index=index)


def sanitize_ranges(values: pd.DataFrame, status: pd.DataFrame) -> tuple:
    """Out-of-range readings (sensor glitches) become missing so they get imputed."""
    values, status = values.copy(), status.copy()
    for metric, (low, high) in config.VALID_RANGES.items():
        bad = values[metric].notna() & ((values[metric] < low) | (values[metric] > high))
        if bad.any():
            logger.warning("%d out-of-range %s value(s) set to missing", int(bad.sum()), metric)
            values.loc[bad, metric] = np.nan
            status.loc[bad, metric] = "missing"
    values["wind_direction"] = values["wind_direction"] % 360
    return values, status


def regularise(values: pd.DataFrame, status: pd.DataFrame, end: Optional[pd.Timestamp] = None) -> tuple:
    """Reindex to a complete hourly UTC grid (gaps become explicit missing rows)."""
    start = values.index.min()
    stop = values.index.max() if end is None else max(values.index.max(), pd.Timestamp(end))
    grid = pd.date_range(start, stop, freq="h", name="timestamp")
    return values.reindex(grid), status.reindex(grid).fillna("missing")


def proxy_rain_probability(values: pd.DataFrame, status: pd.DataFrame) -> tuple:
    """If a source gave no rain probability at all (e.g. ERA5 archive fallback),
    derive a documented proxy from the same-hour precipitation: 100 if > 0.1 mm else 0."""
    metric = "rain_probability_pct"
    if values[metric].notna().any() or not values["precipitation_mm"].notna().any():
        return values, status
    values, status = values.copy(), status.copy()
    precip = values["precipitation_mm"]
    values[metric] = np.where(precip.isna(), np.nan, np.where(precip > 0.1, 100.0, 0.0))
    status.loc[values[metric].notna(), metric] = "default"
    logger.warning("rain_probability_pct missing from all sources: using precipitation-based proxy")
    return values, status


# --------------------------------------------------------------------------- imputation
def _gap_runs(is_missing: pd.Series) -> pd.Series:
    """Length of the missing run each missing cell belongs to (0 where not missing)."""
    group = (~is_missing).cumsum()
    run = is_missing.groupby(group).transform("sum")
    return run.where(is_missing, 0)


def _interpolate(series: pd.Series, metric: str) -> pd.Series:
    """Linear interpolation strictly between valid values; circular for wind direction."""
    if metric == "wind_direction":
        radians = np.deg2rad(series)
        sin = np.sin(radians).interpolate(method="linear", limit_area="inside")
        cos = np.cos(radians).interpolate(method="linear", limit_area="inside")
        angle = pd.Series(np.rad2deg(np.arctan2(sin, cos)) % 360, index=series.index)
        return angle.where(sin.notna() & cos.notna())
    return series.interpolate(method="linear", limit_area="inside")


def impute(
    values: pd.DataFrame,
    status: pd.DataFrame,
    max_gap: int = config.MAX_INTERP_GAP_H,
    seasonal_days: int = config.SEASONAL_MAX_DAYS,
) -> tuple:
    """Fill missing values with the documented strategy and record how each was filled."""
    values, status = values.copy(), status.copy()
    for metric in RAW_METRICS:
        series = values[metric]
        missing = series.isna()
        if not missing.any():
            continue

        if metric == "precipitation_mm":
            values.loc[missing, metric] = config.DEFAULT_PRECIP_MM
            status.loc[missing, metric] = "default"
            continue

        # 1) short gaps: linear interpolation
        interpolated = _interpolate(series, metric)
        short = missing & (_gap_runs(missing) <= max_gap) & interpolated.notna()
        series = series.where(~short, interpolated)
        status.loc[short, metric] = "interp"

        # 2) longer gaps: same hour on the previous 1..seasonal_days days (past data only)
        still_missing = series.isna()
        if still_missing.any():
            for days_back in range(1, seasonal_days + 1):
                series = series.fillna(series.shift(24 * days_back))
            seasonal = still_missing & series.notna()
            status.loc[seasonal, metric] = "seasonal"
        values[metric] = series
    return values, status


# --------------------------------------------------------------------------- quality
def compute_quality(status: pd.DataFrame) -> pd.DataFrame:
    """data_quality_score (0-100) plus imputed / fallback cell counts per hour."""
    credit = status[RAW_METRICS].apply(lambda col: col.map(config.QUALITY_CREDIT)).fillna(0.0)
    return pd.DataFrame(
        {
            "data_quality_score": (credit.mean(axis=1) * 100.0).round(1),
            "imputed_count": status[RAW_METRICS].isin(IMPUTED_STATUSES).sum(axis=1).astype(int),
            "fallback_count": (status[RAW_METRICS] == "secondary").sum(axis=1).astype(int),
        },
        index=status.index,
    )


# --------------------------------------------------------------------------- features
def feature_columns() -> list:
    """Model input columns (excludes targets, raw wind degrees and quality metadata)."""
    cols = [m for m in RAW_METRICS if m != "wind_direction"] + ["wind_dir_sin", "wind_dir_cos"]
    cols += config.CALENDAR_FEATURES
    for base in config.FEATURE_BASE:
        cols += [f"{base}_lag_{h}h" for h in config.LAG_HOURS]
        for window in config.ROLL_WINDOWS_H:
            cols += [f"{base}_roll_mean_{window}h", f"{base}_roll_std_{window}h"]
        cols.append(f"{base}_roc_1h")
    return list(dict.fromkeys(cols))


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from an hourly, gap-free, imputed frame.

    Every feature at hour t depends only on rows <= t (lags, trailing rolling
    windows, 1h difference, calendar), so there is no future leakage.
    Returns only the derived columns (the raw metrics stay in ``raw``).
    """
    base = raw[RAW_METRICS].copy()
    radians = np.deg2rad(base["wind_direction"])
    base["wind_dir_sin"] = np.sin(radians)
    base["wind_dir_cos"] = np.cos(radians)

    index = base.index
    hour = np.asarray(index.hour, dtype=float)
    doy = np.asarray(index.dayofyear, dtype=float)
    derived = {
        "wind_dir_sin": base["wind_dir_sin"],
        "wind_dir_cos": base["wind_dir_cos"],
        "hour_sin": pd.Series(np.sin(2 * np.pi * hour / 24), index=index),
        "hour_cos": pd.Series(np.cos(2 * np.pi * hour / 24), index=index),
        "doy_sin": pd.Series(np.sin(2 * np.pi * (doy - 1) / 365.25), index=index),
        "doy_cos": pd.Series(np.cos(2 * np.pi * (doy - 1) / 365.25), index=index),
    }
    for col in config.FEATURE_BASE:
        series = base[col]
        for hours in config.LAG_HOURS:
            derived[f"{col}_lag_{hours}h"] = series.shift(hours)
        for window in config.ROLL_WINDOWS_H:
            rolling = series.rolling(window, min_periods=window)
            derived[f"{col}_roll_mean_{window}h"] = rolling.mean()
            derived[f"{col}_roll_std_{window}h"] = rolling.std()
        derived[f"{col}_roc_1h"] = series.diff(1)
    return pd.DataFrame(derived, index=index)


def build_targets(raw: pd.DataFrame, horizon: int = config.HORIZON_HOURS) -> pd.DataFrame:
    """target_<metric>(t) = metric(t + horizon). The newest ``horizon`` rows are NaN."""
    targets = {f"{config.TARGET_PREFIX}{m}": raw[m].shift(-horizon) for m in RAW_METRICS}
    return pd.DataFrame(targets, index=raw.index)


# --------------------------------------------------------------------------- orchestration
def run_pipeline(
    primary: pd.DataFrame,
    secondaries: Sequence[pd.DataFrame] = (),
    stored: Optional[pd.DataFrame] = None,
    end: Optional[pd.Timestamp] = None,
) -> tuple:
    """Fuse -> sanitise -> regularise -> impute -> score -> engineer features/targets.

    Returns (frame, status, report). ``frame`` has a ``timestamp`` column, the 8 raw
    metrics, quality columns, features, targets and ``has_target``. ``status`` is
    indexed by timestamp and records the provenance of every cell.
    """
    values, status = fuse_sources(primary, secondaries, stored)
    if values.empty:
        raise ValueError("no data from any source")
    values, status = sanitize_ranges(values, status)
    values, status = regularise(values, status, end=end)
    values, status = proxy_rain_probability(values, status)
    values, status = impute(values, status)

    quality = compute_quality(status)
    derived = build_features(values)
    targets = build_targets(values)
    frame = pd.concat([values, quality, derived, targets], axis=1)

    rows_in = len(frame)
    required = list(dict.fromkeys(RAW_METRICS + feature_columns()))
    frame = frame.dropna(subset=required)
    status = status.reindex(frame.index)
    frame["has_target"] = frame[TARGET_COLUMNS].notna().all(axis=1)
    frame = frame.reset_index()

    report = {
        "rows_in": rows_in,
        "rows_out": len(frame),
        "rows_dropped_warmup_or_unfillable": rows_in - len(frame),
        "live_rows_without_target": int((~frame["has_target"]).sum()),
        "mean_quality": float(frame["data_quality_score"].mean()) if len(frame) else float("nan"),
        "imputed_cells": {m: int(status[m].isin(IMPUTED_STATUSES).sum()) for m in RAW_METRICS},
        "secondary_cells": {m: int((status[m] == "secondary").sum()) for m in RAW_METRICS},
        "stored_cells": {m: int((status[m] == "stored").sum()) for m in RAW_METRICS},
        "newest_timestamp": frame["timestamp"].max().isoformat() if len(frame) else None,
    }
    return frame, status, report
