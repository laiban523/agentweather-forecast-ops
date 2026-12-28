"""Central configuration for AgentWeather (Islamabad, Pakistan)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------- location
CITY = "Islamabad"
COUNTRY = "Pakistan"
LATITUDE = 33.6844
LONGITUDE = 73.0479

# ---------------------------------------------------------------- storage
DATA_DIR = Path(os.getenv("AW_DATA_DIR", ROOT_DIR / "data"))
MODELS_DIR = Path(os.getenv("AW_MODELS_DIR", ROOT_DIR / "models"))

# ---------------------------------------------------------------- metrics
# Six forecast metrics, stored as eight columns (precipitation = mm + probability,
# wind = speed + direction). Units: degC, mm, %, %, UV index, m/s, degrees, US AQI.
RAW_METRICS = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed",
    "wind_direction",
]
HORIZON_HOURS = 24
TARGET_PREFIX = "target_"
TARGET_COLUMNS = [f"{TARGET_PREFIX}{m}" for m in RAW_METRICS]

# Plausible physical ranges. Values outside become missing and get imputed.
VALID_RANGES = {
    "aqi": (0.0, 500.0),
    "temperature_c": (-50.0, 60.0),
    "precipitation_mm": (0.0, 500.0),
    "rain_probability_pct": (0.0, 100.0),
    "humidity_pct": (0.0, 100.0),
    "uv_index": (0.0, 20.0),
    "wind_speed": (0.0, 120.0),
    "wind_direction": (0.0, 360.0),
}

# ---------------------------------------------------------------- imputation
MAX_INTERP_GAP_H = 3        # linear interpolation only for gaps <= 3 hours
SEASONAL_MAX_DAYS = 7       # longer gaps: same hour of the previous 1..7 days
DEFAULT_PRECIP_MM = 0.0     # missing precipitation -> 0.0

# ---------------------------------------------------------------- data quality
# Credit given to each metric value of an hour, by where the value came from.
# data_quality_score = 100 * mean(credit over the 8 metrics).
QUALITY_CREDIT = {
    "primary": 1.0,     # Open-Meteo value
    "secondary": 0.8,   # OpenWeather / AQICN fallback value
    "stored": 0.9,      # re-used from the feature store during an API outage
    "interp": 0.5,      # linear interpolation (gap <= 3h)
    "seasonal": 0.3,    # same hour of a previous day
    "default": 0.2,     # hard default (precipitation = 0.0) or proxy value
    "missing": 0.0,
}

# ---------------------------------------------------------------- features
LAG_HOURS = (1, 3, 24)
ROLL_WINDOWS_H = (6, 24)
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
# Columns that get lag / rolling / rate-of-change features. Wind direction is
# represented by its sin/cos components, never by raw degrees.
FEATURE_BASE = [
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "rain_probability_pct",
    "humidity_pct",
    "uv_index",
    "wind_speed",
    "wind_dir_sin",
    "wind_dir_cos",
]
