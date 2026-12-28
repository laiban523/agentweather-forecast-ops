"""Shared building blocks of the training pipeline (Islamabad, 24h horizon).

Everything here is deliberately free of model code so it can be unit-tested on
its own: chronological split with an embargo gap, train-only scaling, target
definitions (including circular wind direction), metrics and the naive baseline.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from src import config

SEED = 42
VAL_DAYS = 28          # newest 4 weeks are the validation window
GAP_HOURS = 24         # embargo between the last training row and the first validation row
MIN_TRAIN_ROWS = 24 * 30
REPORT_DIR = config.ROOT_DIR / "report"
FIG_DIR = REPORT_DIR / "figures"

# Columns that are never model inputs. Raw wind direction (degrees) is circular,
# so the model sees only its sin/cos components.
NON_FEATURE_COLUMNS = {
    "timestamp",
    "has_target",
    "data_quality_score",
    "imputed_count",
    "fallback_count",
    "wind_direction",
}


# --------------------------------------------------------------------------- targets
@dataclass(frozen=True)
class TargetSpec:
    """One forecast target (a raw metric) and how a model's raw output maps back to it."""

    name: str                    # raw metric name, e.g. "aqi"
    columns: tuple               # target columns the model is trained on
    lo: float
    hi: float
    circular: bool = False       # wind direction: outputs are (sin, cos)

    @property
    def n_outputs(self) -> int:
        return len(self.columns)


WIND_SIN_TARGET = "target_wind_dir_sin"
WIND_COS_TARGET = "target_wind_dir_cos"


def build_target_specs() -> dict:
    specs = {}
    for metric in config.RAW_METRICS:
        lo, hi = config.VALID_RANGES[metric]
        if metric == "wind_direction":
            specs[metric] = TargetSpec(metric, (WIND_SIN_TARGET, WIND_COS_TARGET), lo, hi, circular=True)
        else:
            specs[metric] = TargetSpec(metric, (f"{config.TARGET_PREFIX}{metric}",), lo, hi)
    return specs


TARGET_SPECS = build_target_specs()


def add_circular_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin/cos of the 24h-ahead wind direction (NaN where the target is unknown)."""
    out = df.copy()
    radians = np.deg2rad(out[f"{config.TARGET_PREFIX}wind_direction"].astype(float))
    out[WIND_SIN_TARGET] = np.sin(radians)
    out[WIND_COS_TARGET] = np.cos(radians)
    return out


def to_degrees(sin: np.ndarray, cos: np.ndarray) -> np.ndarray:
    """Rebuild a compass bearing in [0, 360) from its sin/cos components."""
    return (np.degrees(np.arctan2(sin, cos)) + 360.0) % 360.0


def circular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed smallest angular difference a - b in degrees, in [-180, 180)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


def finalise_predictions(spec: TargetSpec, raw: np.ndarray) -> np.ndarray:
    """Raw model output -> physical units of the metric, clipped to its valid range."""
    raw = np.asarray(raw, dtype=float)
    if spec.circular:
        raw = raw.reshape(len(raw), 2)
        return to_degrees(raw[:, 0], raw[:, 1])
    return np.clip(raw.reshape(-1), spec.lo, spec.hi)


def truth_in_units(spec: TargetSpec, frame: pd.DataFrame) -> np.ndarray:
    """Observed 24h-ahead value of the metric (degrees for wind direction)."""
    return frame[f"{config.TARGET_PREFIX}{spec.name}"].to_numpy(dtype=float)


def target_matrix(spec: TargetSpec, frame: pd.DataFrame) -> np.ndarray:
    return frame[list(spec.columns)].to_numpy(dtype=float)


# --------------------------------------------------------------------------- features
def feature_columns(df: pd.DataFrame) -> list:
    """Model inputs: every numeric column except identifiers, quality meta and targets."""
    cols = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS or col.startswith(config.TARGET_PREFIX):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


# --------------------------------------------------------------------------- split
@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    live: pd.DataFrame      # newest rows without a target (used for live forecasting, never trained on)
    info: dict = field(default_factory=dict)


def chronological_split(
    df: pd.DataFrame,
    val_days: int = VAL_DAYS,
    gap_hours: int = GAP_HOURS,
    min_train_rows: int = MIN_TRAIN_ROWS,
) -> Split:
    """Time-ordered split: validation = newest `val_days` of labelled rows; training stops
    `gap_hours` before validation starts so no training target overlaps the validation window.
    Rows are never shuffled."""
    if df.empty:
        raise ValueError("no feature rows to split")
    frame = df.sort_values("timestamp").reset_index(drop=True)
    labelled = frame[frame["has_target"].astype(bool)]
    if labelled.empty:
        raise ValueError("no rows with a 24h-ahead target")
    last = labelled["timestamp"].max()
    val_start = last - pd.Timedelta(days=val_days) + pd.Timedelta(hours=1)
    train_stop = val_start - pd.Timedelta(hours=gap_hours)      # exclusive
    train = labelled[labelled["timestamp"] < train_stop].reset_index(drop=True)
    val = labelled[labelled["timestamp"] >= val_start].reset_index(drop=True)
    live = frame[~frame["has_target"].astype(bool)].reset_index(drop=True)
    if len(train) < min_train_rows:
        raise ValueError(f"only {len(train)} training rows (need at least {min_train_rows}); backfill more history")
    if val.empty:
        raise ValueError("validation window is empty")
    info = {
        "val_days": int(val_days),
        "gap_hours": int(gap_hours),
        "train_start": train["timestamp"].min().isoformat(),
        "train_end": train["timestamp"].max().isoformat(),
        "val_start": val["timestamp"].min().isoformat(),
        "val_end": val["timestamp"].max().isoformat(),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_live": int(len(live)),
        "shuffled": False,
    }
    return Split(train=train, val=val, live=live, info=info)


# --------------------------------------------------------------------------- scaling
class FeatureScaler:
    """Standardiser fitted on training rows only. Missing values become the training mean."""

    def __init__(self) -> None:
        self.columns: list = []
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, frame: pd.DataFrame, columns: Iterable[str]) -> "FeatureScaler":
        self.columns = list(columns)
        values = frame[self.columns].to_numpy(dtype=float)
        self.mean_ = np.nanmean(values, axis=0)
        scale = np.nanstd(values, axis=0)
        scale[~np.isfinite(scale) | (scale < 1e-9)] = 1.0
        self.scale_ = scale
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("scaler is not fitted")
        values = frame[self.columns].to_numpy(dtype=float)
        values = np.where(np.isfinite(values), values, self.mean_)
        return (values - self.mean_) / self.scale_

    def state(self) -> dict:
        return {"columns": self.columns, "mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_state(cls, state: dict) -> "FeatureScaler":
        scaler = cls()
        scaler.columns = list(state["columns"])
        scaler.mean_ = np.asarray(state["mean"], dtype=float)
        scaler.scale_ = np.asarray(state["scale"], dtype=float)
        return scaler


# --------------------------------------------------------------------------- metrics
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, circular: bool = False) -> dict:
    """RMSE, MAE and R². For bearings the residuals are circular and R² is measured
    against the circular mean of the observations."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": 0}
    resid = circular_diff(y_pred, y_true) if circular else y_pred - y_true
    sse = float(np.sum(resid ** 2))
    if circular:
        centre = np.degrees(np.arctan2(np.mean(np.sin(np.radians(y_true))), np.mean(np.cos(np.radians(y_true)))))
        sst = float(np.sum(circular_diff(y_true, centre) ** 2))
    else:
        sst = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(sse / len(y_true))),
        "mae": float(np.mean(np.abs(resid))),
        "r2": float(1.0 - sse / sst) if sst > 1e-12 else float("nan"),
        "n": int(len(y_true)),
    }


def naive_baseline(spec: TargetSpec, frame: pd.DataFrame) -> np.ndarray:
    """24h persistence: the forecast for t+24h is the value observed at t."""
    return frame[spec.name].to_numpy(dtype=float)


# --------------------------------------------------------------------------- io helpers
def load_frame(storage=None) -> pd.DataFrame:
    """All feature rows from the unified storage (Hopsworks + local), with circular targets."""
    if storage is None:
        from src.utils.storage import Storage

        storage = Storage()
    df = storage.read_features()
    if df is None or df.empty:
        raise RuntimeError("feature store is empty - run: python -m src.ingestion.ingest --mode backfill --days 365")
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["has_target"] = df["has_target"].astype(bool)
    return add_circular_targets(df)


def write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return str(value)
