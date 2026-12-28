"""HTTP clients for the data sources.

Primary   : Open-Meteo (weather, air quality, historical forecast / archive). No key.
Secondary : AQICN (live AQI) and OpenWeather free tier (live weather, air pollution
            live + history). Both optional.

Every fetcher returns a frame indexed by hourly UTC ``timestamp`` whose columns are
a subset of ``config.RAW_METRICS`` (units: degC, mm, %, %, UV, m/s, degrees, US AQI).
Fetchers raise ``SourceError`` on failure; callers decide how to degrade.
"""
from __future__ import annotations

import logging
import time
from datetime import date, timedelta
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import requests

from src import config
from src.ingestion.processing import align_to_utc_hour, empty_frame

logger = logging.getLogger(__name__)

OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HISTORICAL_FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_AIR_QUALITY = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPENWEATHER_WEATHER = "https://api.openweathermap.org/data/2.5/weather"
OPENWEATHER_AIR = "https://api.openweathermap.org/data/2.5/air_pollution"
OPENWEATHER_AIR_HISTORY = "https://api.openweathermap.org/data/2.5/air_pollution/history"
AQICN_FEED = "https://api.waqi.info/feed/geo:{lat};{lon}/"

# Open-Meteo variable -> our column name
OM_WEATHER_RENAME = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precipitation_mm",
    "precipitation_probability": "rain_probability_pct",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}
# The ERA5 archive has no UV index or precipitation probability.
OM_ARCHIVE_RENAME = {
    k: v for k, v in OM_WEATHER_RENAME.items() if k not in ("uv_index", "precipitation_probability")
}
OM_AQ_RENAME = {"us_aqi": "aqi"}

_SECRET_PARAMS = ("appid", "token", "key", "api_key")
_sleep = time.sleep  # patched in tests


class SourceError(RuntimeError):
    """A data source could not be reached or returned unusable data."""


# --------------------------------------------------------------------------- http
def _redact(text: str, params: Optional[dict]) -> str:
    for name in _SECRET_PARAMS:
        secret = (params or {}).get(name)
        if secret:
            text = text.replace(str(secret), "***")
    return text


def http_get_json(
    url: str,
    params: Optional[dict] = None,
    *,
    timeout: float = 30.0,
    retries: int = 3,
    backoff: float = 2.0,
    session=None,
) -> dict:
    """GET JSON with retry + exponential backoff on 429/5xx/network errors.

    4xx errors other than 429 (bad request, bad key) are not retried. API keys are
    redacted from raised messages.
    """
    getter = (session or requests).get
    last_error = "unknown error"
    for attempt in range(retries):
        retryable = True
        try:
            response = getter(url, params=params, timeout=timeout)
            code = response.status_code
            if code in (429, 500, 502, 503, 504):
                last_error = f"HTTP {code}"
            elif code >= 400:
                retryable = False
                last_error = f"HTTP {code}: {response.text[:200]}"
            else:
                return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
        if not retryable:
            break
        if attempt < retries - 1:
            _sleep(backoff * (2 ** attempt))
    raise SourceError(_redact(f"{url} failed: {last_error}", params))


def _location() -> dict:
    return {"latitude": config.LATITUDE, "longitude": config.LONGITUDE, "timezone": "UTC"}


def _date_chunks(start: date, end: date, days: int) -> Iterator[tuple]:
    cursor = start
    while cursor <= end:
        stop = min(cursor + timedelta(days=days - 1), end)
        yield cursor, stop
        cursor = stop + timedelta(days=1)


def _combine(frames: list) -> pd.DataFrame:
    if not frames:
        return empty_frame()
    stacked = pd.concat(frames).reset_index()
    return align_to_utc_hour(stacked)


# --------------------------------------------------------------------------- Open-Meteo
def parse_open_meteo_hourly(payload: dict, rename: dict) -> pd.DataFrame:
    """Open-Meteo ``hourly`` payload -> hourly UTC frame with our column names."""
    hourly = (payload or {}).get("hourly") or {}
    if "time" not in hourly:
        raise SourceError("Open-Meteo response has no hourly.time")
    frame = pd.DataFrame(hourly).rename(columns={"time": "timestamp", **rename})
    keep = ["timestamp"] + [c for c in rename.values() if c in frame.columns]
    return align_to_utc_hour(frame[keep])


def fetch_open_meteo_weather_live(lookback_days: int = 7, session=None) -> pd.DataFrame:
    """Recent hours (model analysis) plus today's forecast hours from the forecast API.

    Callers must drop hours after "now" before building features.
    """
    lookback_days = int(min(max(lookback_days, 1), 92))
    params = {
        **_location(),
        "hourly": ",".join(OM_WEATHER_RENAME),
        "wind_speed_unit": "ms",
        "past_days": lookback_days,
        "forecast_days": 1,
    }
    return parse_open_meteo_hourly(http_get_json(OPEN_METEO_FORECAST, params, session=session), OM_WEATHER_RENAME)


def fetch_open_meteo_aq_live(lookback_days: int = 7, session=None) -> pd.DataFrame:
    lookback_days = int(min(max(lookback_days, 1), 92))
    params = {**_location(), "hourly": ",".join(OM_AQ_RENAME), "past_days": lookback_days, "forecast_days": 1}
    return parse_open_meteo_hourly(http_get_json(OPEN_METEO_AIR_QUALITY, params, session=session), OM_AQ_RENAME)


def fetch_open_meteo_weather_history(
    start: date, end: date, chunk_days: int = 90, session=None
) -> pd.DataFrame:
    """Historical weather for [start, end] (UTC dates).

    Uses the Historical Forecast API (same forecast model family as the live job,
    includes UV index and rain probability). If a chunk fails, falls back to the
    ERA5 archive for that chunk (no UV / rain probability; those get imputed).
    """
    frames, failed = [], 0
    for chunk_start, chunk_end in _date_chunks(start, end, chunk_days):
        window = {"start_date": chunk_start.isoformat(), "end_date": chunk_end.isoformat(), "wind_speed_unit": "ms"}
        try:
            payload = http_get_json(
                OPEN_METEO_HISTORICAL_FORECAST,
                {**_location(), **window, "hourly": ",".join(OM_WEATHER_RENAME)},
                session=session,
            )
            frames.append(parse_open_meteo_hourly(payload, OM_WEATHER_RENAME))
            continue
        except SourceError as exc:
            logger.warning("Historical Forecast API failed for %s..%s (%s); trying ERA5 archive", chunk_start, chunk_end, exc)
        try:
            payload = http_get_json(
                OPEN_METEO_ARCHIVE,
                {**_location(), **window, "hourly": ",".join(OM_ARCHIVE_RENAME)},
                session=session,
            )
            frames.append(parse_open_meteo_hourly(payload, OM_ARCHIVE_RENAME))
        except SourceError as exc:
            failed += 1
            logger.error("Weather history unavailable for %s..%s: %s", chunk_start, chunk_end, exc)
    if not frames:
        raise SourceError("Open-Meteo weather history unavailable for every requested chunk")
    if failed:
        logger.warning("%d weather history chunk(s) missing; gaps will be imputed", failed)
    return _combine(frames)


def fetch_open_meteo_aq_history(start: date, end: date, chunk_days: int = 60, session=None) -> pd.DataFrame:
    """Historical US AQI. A failed chunk is skipped (later filled by secondary / imputation)."""
    frames = []
    for chunk_start, chunk_end in _date_chunks(start, end, chunk_days):
        params = {
            **_location(),
            "start_date": chunk_start.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(OM_AQ_RENAME),
        }
        try:
            frames.append(parse_open_meteo_hourly(http_get_json(OPEN_METEO_AIR_QUALITY, params, session=session), OM_AQ_RENAME))
        except SourceError as exc:
            logger.warning("Air-quality history unavailable for %s..%s: %s", chunk_start, chunk_end, exc)
    return _combine(frames)


# --------------------------------------------------------------------------- AQI conversion
# US EPA AQI breakpoints (PM2.5 per the 2024 revision). Piecewise-linear via np.interp;
# the one-step jumps between bins (e.g. 9.0 -> 9.1) are interpolated, which is within
# rounding of the official formula.
_PM25_X = [0, 9.0, 9.1, 35.4, 35.5, 55.4, 55.5, 125.4, 125.5, 225.4, 225.5, 325.4]
_PM25_Y = [0, 50, 51, 100, 101, 150, 151, 200, 201, 300, 301, 500]
_PM10_X = [0, 54, 55, 154, 155, 254, 255, 354, 355, 424, 425, 504, 505, 604]
_PM10_Y = [0, 50, 51, 100, 101, 150, 151, 200, 201, 300, 301, 400, 401, 500]


def pm_to_us_aqi(pm25, pm10=None) -> np.ndarray:
    """US AQI from PM2.5 (and optionally PM10) in ug/m3: the larger sub-index wins.
    Gases (O3, NO2, ...) are ignored; PM dominates in Islamabad."""
    aqi = np.interp(np.asarray(pm25, dtype=float), _PM25_X, _PM25_Y)
    if pm10 is not None:
        aqi = np.fmax(aqi, np.interp(np.asarray(pm10, dtype=float), _PM10_X, _PM10_Y))
    return np.round(aqi)


# --------------------------------------------------------------------------- OpenWeather
def _unix_hour(timestamp) -> pd.Timestamp:
    return pd.to_datetime(timestamp, unit="s", utc=True).floor("h")


def fetch_openweather_weather_current(api_key: str, session=None) -> pd.DataFrame:
    """Current conditions (free tier): temperature, humidity, wind (m/s), rain last hour."""
    payload = http_get_json(
        OPENWEATHER_WEATHER,
        {"lat": config.LATITUDE, "lon": config.LONGITUDE, "appid": api_key, "units": "metric"},
        session=session,
    )
    try:
        row = {
            "timestamp": _unix_hour(payload["dt"]),
            "temperature_c": payload["main"]["temp"],
            "humidity_pct": payload["main"]["humidity"],
            "wind_speed": payload["wind"]["speed"],
            "wind_direction": payload["wind"].get("deg"),
            # OpenWeather omits "rain" when it is not raining
            "precipitation_mm": (payload.get("rain") or {}).get("1h", 0.0),
        }
    except (KeyError, TypeError) as exc:
        raise SourceError(f"unexpected OpenWeather weather payload: {exc}") from exc
    return align_to_utc_hour(pd.DataFrame([row]))


def _openweather_air_frame(items: list) -> pd.DataFrame:
    rows = []
    for item in items:
        comp = item.get("components") or {}
        rows.append({"timestamp": _unix_hour(item["dt"]), "pm25": comp.get("pm2_5"), "pm10": comp.get("pm10")})
    if not rows:
        return empty_frame()
    frame = pd.DataFrame(rows)
    frame["aqi"] = pm_to_us_aqi(frame["pm25"].astype(float), frame["pm10"].astype(float))
    return align_to_utc_hour(frame[["timestamp", "aqi"]])


def fetch_openweather_air_current(api_key: str, session=None) -> pd.DataFrame:
    payload = http_get_json(
        OPENWEATHER_AIR,
        {"lat": config.LATITUDE, "lon": config.LONGITUDE, "appid": api_key},
        session=session,
    )
    return _openweather_air_frame(payload.get("list") or [])


def fetch_openweather_air_history(
    api_key: str, start: pd.Timestamp, end: pd.Timestamp, chunk_days: int = 30, session=None
) -> pd.DataFrame:
    """Hourly pollutant history (free tier) converted to US AQI. Failed chunks are skipped."""
    frames = []
    cursor = pd.Timestamp(start)
    stop = pd.Timestamp(end)
    while cursor < stop:
        chunk_end = min(cursor + pd.Timedelta(days=chunk_days), stop)
        params = {
            "lat": config.LATITUDE,
            "lon": config.LONGITUDE,
            "start": int(cursor.timestamp()),
            "end": int(chunk_end.timestamp()),
            "appid": api_key,
        }
        try:
            payload = http_get_json(OPENWEATHER_AIR_HISTORY, params, session=session)
            frames.append(_openweather_air_frame(payload.get("list") or []))
        except SourceError as exc:
            logger.warning("OpenWeather air history chunk failed: %s", exc)
        cursor = chunk_end
    return _combine([f for f in frames if not f.empty])


def fetch_openweather_live(api_key: str, session=None) -> pd.DataFrame:
    """Current weather + air pollution; either may fail independently."""
    frames, errors = [], []
    for fetcher in (fetch_openweather_weather_current, fetch_openweather_air_current):
        try:
            frames.append(fetcher(api_key, session=session))
        except SourceError as exc:
            errors.append(str(exc))
    if not frames:
        raise SourceError("; ".join(errors))
    merged = frames[0]
    for other in frames[1:]:
        merged = merged.join(other, how="outer", rsuffix="_dup")
    return merged


# --------------------------------------------------------------------------- AQICN
def fetch_aqicn_current(token: str, session=None) -> pd.DataFrame:
    """Nearest-station US AQI. The reading is stamped with the station's own time,
    so a stale reading lands on an old hour instead of being passed off as current."""
    url = AQICN_FEED.format(lat=config.LATITUDE, lon=config.LONGITUDE)
    payload = http_get_json(url, {"token": token}, session=session)
    if payload.get("status") != "ok":
        raise SourceError(f"AQICN status={payload.get('status')}")
    data = payload.get("data") or {}
    try:
        aqi = float(data.get("aqi"))
    except (TypeError, ValueError) as exc:  # station reports "-" when it has no value
        raise SourceError("AQICN returned no numeric AQI") from exc
    iso = (data.get("time") or {}).get("iso")
    stamp = pd.to_datetime(iso, utc=True, errors="coerce") if iso else pd.NaT
    if pd.isna(stamp):
        stamp = pd.Timestamp.now(tz="UTC")
    return align_to_utc_hour(pd.DataFrame([{"timestamp": stamp, "aqi": aqi}]))


def fetch_secondary_live(
    openweather_key: Optional[str], aqicn_token: Optional[str], session=None
) -> tuple:
    """Secondary live frames in priority order (AQICN, then OpenWeather) + error strings."""
    frames, errors = [], []
    if aqicn_token:
        try:
            frames.append(fetch_aqicn_current(aqicn_token, session=session))
        except SourceError as exc:
            errors.append(f"aqicn: {exc}")
    if openweather_key:
        try:
            frames.append(fetch_openweather_live(openweather_key, session=session))
        except SourceError as exc:
            errors.append(f"openweather: {exc}")
    return frames, errors
