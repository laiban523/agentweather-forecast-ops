"""Phase 1 tests: UTC alignment, imputation, quality score, storage fallback, leakage.

Everything runs offline: API payloads are mocked, Hopsworks is replaced by stubs.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.config import RAW_METRICS, TARGET_COLUMNS
from src.ingestion import ingest, processing as proc, sources
from src.ingestion.sources import SourceError
from src.utils.storage import (
    AGENT_CALL_LOG,
    DRIFT_LOG,
    FORECAST_LEDGER,
    Storage,
    classify_error,
    new_id,
)


# --------------------------------------------------------------------------- helpers
def synthetic_raw(hours=400, start="2026-01-01 00:00", seed=0):
    """Smooth, in-range hourly frame with all 8 raw metrics (UTC index)."""
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC", name="timestamp")
    return pd.DataFrame(
        {
            "aqi": 120 + 30 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 3, hours),
            "temperature_c": 20 + 8 * np.sin(2 * np.pi * (t - 9) / 24) + rng.normal(0, 0.3, hours),
            "precipitation_mm": np.clip(rng.normal(0, 0.5, hours), 0, None),
            "rain_probability_pct": np.clip(30 + 20 * np.sin(t / 17) + rng.normal(0, 3, hours), 0, 100),
            "humidity_pct": np.clip(55 + 20 * np.cos(2 * np.pi * t / 24) + rng.normal(0, 2, hours), 0, 100),
            "uv_index": np.clip(8 * np.sin(2 * np.pi * (t - 6) / 24), 0, None),
            "wind_speed": 3 + np.abs(rng.normal(0, 1, hours)),
            "wind_direction": (200 + 40 * np.sin(t / 30)) % 360,
        },
        index=index,
    )


def all_primary_status(index):
    return pd.DataFrame("primary", index=index, columns=RAW_METRICS, dtype=object)


class FakeBackend:
    """Stand-in for the Hopsworks backend."""

    def __init__(self, fail_on=None, error=None):
        self.fail_on, self.error = fail_on, error
        self.inserts, self.reads, self.registered = [], 0, []

    def insert(self, spec, df):
        if self.fail_on == "insert":
            raise self.error
        self.inserts.append((spec.name, len(df)))

    def read(self, spec):
        self.reads += 1
        if self.fail_on == "read":
            raise self.error
        return pd.DataFrame()

    def register_model(self, metric, path, meta):
        self.registered.append((metric, meta["version"]))
        return 1

    def best_model(self, metric):
        return None


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("AW_FORCE_LOCAL", "HOPSWORKS_API_KEY", "OPENWEATHER_API_KEY", "AQICN_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def storage(tmp_path):
    return Storage(data_dir=tmp_path / "data", models_dir=tmp_path / "models", force_local=True)


# --------------------------------------------------------------------------- UTC hourly alignment
def test_align_converts_to_utc_floors_to_hour_and_merges_duplicates():
    df = pd.DataFrame(
        {
            "timestamp": ["2026-03-01T05:20:00+05:00", "2026-03-01T00:40:00+00:00", "2026-03-01T01:10:00+00:00"],
            "temperature_c": [10.0, 20.0, 30.0],
        }
    )
    out = proc.align_to_utc_hour(df)
    assert str(out.index.tz) == "UTC"
    assert list(out.index) == [pd.Timestamp("2026-03-01 00:00", tz="UTC"), pd.Timestamp("2026-03-01 01:00", tz="UTC")]
    assert out["temperature_c"].tolist() == [15.0, 30.0]  # 05:20+05:00 == 00:20 UTC, merged with 00:40


def test_align_uses_circular_mean_for_wind_direction():
    df = pd.DataFrame({"timestamp": ["2026-03-01T00:10Z", "2026-03-01T00:50Z"], "wind_direction": [350.0, 10.0]})
    angle = proc.align_to_utc_hour(df)["wind_direction"].iloc[0]
    assert min(angle, 360 - angle) < 1e-6  # ~0 degrees, not 180


def test_parse_open_meteo_payload_maps_columns_to_utc_hours():
    payload = {
        "hourly": {
            "time": ["2026-03-01T00:00", "2026-03-01T01:00"],
            "temperature_2m": [10, 11],
            "relative_humidity_2m": [50, 55],
            "precipitation": [0, 0.2],
            "precipitation_probability": [5, 10],
            "uv_index": [0, 0.5],
            "wind_speed_10m": [2, 3],
            "wind_direction_10m": [90, 100],
        }
    }
    out = sources.parse_open_meteo_hourly(payload, sources.OM_WEATHER_RENAME)
    assert str(out.index.tz) == "UTC"
    assert set(out.columns) == set(sources.OM_WEATHER_RENAME.values())
    assert out.loc["2026-03-01 01:00", "uv_index"] == 0.5
    with pytest.raises(SourceError):
        sources.parse_open_meteo_hourly({}, sources.OM_WEATHER_RENAME)


def test_http_retries_server_errors_and_redacts_keys(monkeypatch):
    monkeypatch.setattr(sources, "_sleep", lambda s: None)

    class Resp:
        def __init__(self, code, body=None, text=""):
            self.status_code, self._body, self.text = code, body, text

        def json(self):
            return self._body

    class Session:
        def __init__(self, responses):
            self.responses, self.calls = list(responses), 0

        def get(self, url, params=None, timeout=None):
            self.calls += 1
            return self.responses.pop(0)

    flaky = Session([Resp(429), Resp(503), Resp(200, {"ok": True})])
    assert sources.http_get_json("http://x", {}, session=flaky) == {"ok": True}
    assert flaky.calls == 3

    bad_key = Session([Resp(401, text="invalid key SECRET123")])
    with pytest.raises(SourceError) as err:
        sources.http_get_json("http://x", {"appid": "SECRET123"}, session=bad_key)
    assert bad_key.calls == 1  # 4xx (not 429) is not retried
    assert "SECRET123" not in str(err.value)


def test_pm_to_us_aqi_breakpoints():
    assert sources.pm_to_us_aqi([0.0])[0] == 0
    assert sources.pm_to_us_aqi([35.4])[0] == 100
    assert sources.pm_to_us_aqi([55.5])[0] == 151
    assert sources.pm_to_us_aqi([1000.0])[0] == 500
    # PM10 sub-index dominates: PM2.5=10 -> 53, PM10=300 -> 173
    assert sources.pm_to_us_aqi([10.0], [300.0])[0] == 173


# --------------------------------------------------------------------------- fusion
def test_fusion_keeps_primary_and_fills_gaps_from_secondary_in_priority_order():
    idx = pd.date_range("2026-03-01", periods=3, freq="h", tz="UTC", name="timestamp")
    primary = pd.DataFrame({"temperature_c": [10.0, np.nan, np.nan]}, index=idx)
    first = pd.DataFrame({"temperature_c": [99.0, 11.0, np.nan]}, index=idx)
    second = pd.DataFrame({"temperature_c": [98.0, 98.0, 12.0]}, index=idx)
    values, status = proc.fuse_sources(primary, [first, second])
    assert values["temperature_c"].tolist() == [10.0, 11.0, 12.0]
    assert status["temperature_c"].tolist() == ["primary", "secondary", "secondary"]
    assert (status["aqi"] == "missing").all()  # no source has AQI


# --------------------------------------------------------------------------- imputation
def test_gap_up_to_3h_is_linearly_interpolated_longer_gap_uses_24h_seasonal_fill():
    raw = synthetic_raw(120)
    original = raw.copy()
    raw.loc[raw.index[50:53], "temperature_c"] = np.nan   # 3h gap -> interpolate
    raw.loc[raw.index[70:74], "temperature_c"] = np.nan   # 4h gap -> seasonal
    status = all_primary_status(raw.index)
    status.loc[raw["temperature_c"].isna(), "temperature_c"] = "missing"

    values, new_status = proc.impute(raw, status)

    left, right = original["temperature_c"].iloc[49], original["temperature_c"].iloc[53]
    expected = np.linspace(left, right, 5)[1:4]
    assert np.allclose(values["temperature_c"].iloc[50:53], expected)
    assert (new_status["temperature_c"].iloc[50:53] == "interp").all()

    assert np.allclose(values["temperature_c"].iloc[70:74].to_numpy(), original["temperature_c"].iloc[46:50].to_numpy())
    assert (new_status["temperature_c"].iloc[70:74] == "seasonal").all()
    assert values["temperature_c"].isna().sum() == 0


def test_trailing_gap_uses_seasonal_fill_not_interpolation():
    raw = synthetic_raw(100)
    raw.loc[raw.index[-2:], "humidity_pct"] = np.nan
    status = all_primary_status(raw.index)
    status.loc[raw.index[-2:], "humidity_pct"] = "missing"
    values, new_status = proc.impute(raw, status)
    assert (new_status["humidity_pct"].iloc[-2:] == "seasonal").all()
    assert not values["humidity_pct"].isna().any()


def test_wind_direction_is_interpolated_around_the_circle():
    idx = pd.date_range("2026-03-01", periods=5, freq="h", tz="UTC", name="timestamp")
    raw = synthetic_raw(5, start="2026-03-01")
    raw["wind_direction"] = [350.0, np.nan, np.nan, 10.0, 10.0]
    status = all_primary_status(idx)
    status.loc[idx[1:3], "wind_direction"] = "missing"
    values, _ = proc.impute(raw, status)
    middle = values["wind_direction"].iloc[1:3].to_numpy()
    assert np.all(np.minimum(middle, 360 - middle) < 15)  # passes through ~0, not ~180


def test_missing_precipitation_becomes_zero():
    raw = synthetic_raw(30)
    raw.loc[raw.index[10:20], "precipitation_mm"] = np.nan  # even a long gap
    status = all_primary_status(raw.index)
    status.loc[raw.index[10:20], "precipitation_mm"] = "missing"
    values, new_status = proc.impute(raw, status)
    assert (values["precipitation_mm"].iloc[10:20] == 0.0).all()
    assert (new_status["precipitation_mm"].iloc[10:20] == "default").all()


def test_out_of_range_readings_are_treated_as_missing():
    raw = synthetic_raw(10)
    raw.loc[raw.index[3], "humidity_pct"] = 180.0
    raw.loc[raw.index[4], "uv_index"] = -5.0
    values, status = proc.sanitize_ranges(raw, all_primary_status(raw.index))
    assert np.isnan(values["humidity_pct"].iloc[3]) and status["humidity_pct"].iloc[3] == "missing"
    assert np.isnan(values["uv_index"].iloc[4])


# --------------------------------------------------------------------------- data_quality_score
def test_data_quality_score_reflects_source_and_imputation():
    idx = pd.date_range("2026-03-01", periods=3, freq="h", tz="UTC")
    status = all_primary_status(idx)
    status.loc[idx[1], "temperature_c"] = "interp"                       # 7 x 1.0 + 0.5
    status.loc[idx[2], ["aqi", "uv_index"]] = "secondary"                # 6 x 1.0 + 2 x 0.8
    status.loc[idx[2], "precipitation_mm"] = "default"                   # + 0.2 instead of 1.0
    quality = proc.compute_quality(status)
    assert quality["data_quality_score"].iloc[0] == 100.0
    assert quality["data_quality_score"].iloc[1] == pytest.approx(93.75, abs=0.06)
    assert quality["data_quality_score"].iloc[2] == pytest.approx((5 + 1.6 + 0.2) / 8 * 100, abs=0.06)
    assert quality["imputed_count"].tolist() == [0, 1, 1]
    assert quality["fallback_count"].tolist() == [0, 0, 2]


# --------------------------------------------------------------------------- leakage
def test_features_never_use_future_data():
    raw = synthetic_raw(300)
    full = proc.build_features(raw)
    for cut in (60, 150, 299):
        truncated = proc.build_features(raw.iloc[: cut + 1])
        pd.testing.assert_series_equal(truncated.iloc[-1], full.iloc[cut], check_names=False)
    # corrupting everything after t must not change features at t
    tampered = raw.copy()
    tampered.iloc[201:] = tampered.iloc[201:] * -999
    pd.testing.assert_series_equal(proc.build_features(tampered).iloc[200], full.iloc[200], check_names=False)


def test_lags_rolling_and_calendar_are_computed_as_documented():
    raw = synthetic_raw(100)
    feats = proc.build_features(raw)
    t = 60
    assert feats["temperature_c_lag_1h"].iloc[t] == raw["temperature_c"].iloc[t - 1]
    assert feats["temperature_c_lag_24h"].iloc[t] == raw["temperature_c"].iloc[t - 24]
    assert feats["aqi_roll_mean_6h"].iloc[t] == pytest.approx(raw["aqi"].iloc[t - 5 : t + 1].mean())
    assert feats["aqi_roc_1h"].iloc[t] == pytest.approx(raw["aqi"].iloc[t] - raw["aqi"].iloc[t - 1])
    # cyclical hour: 00:00 -> (sin 0, cos 1); 23:00 sits right next to 00:00
    midnight, eleven_pm = raw.index.hour == 0, raw.index.hour == 23
    assert feats["hour_sin"][midnight].abs().max() < 1e-12 and np.allclose(feats["hour_cos"][midnight], 1.0)
    assert abs(feats["hour_sin"][eleven_pm].iloc[0] - feats["hour_sin"][midnight].iloc[0]) < 0.3
    assert "hour" not in feats.columns and set(proc.feature_columns()) <= set(feats.columns) | set(RAW_METRICS)


def test_targets_are_shifted_24h_and_newest_24_rows_have_none():
    raw = synthetic_raw(100)
    targets = proc.build_targets(raw)
    assert targets["target_temperature_c"].iloc[10] == raw["temperature_c"].iloc[34]
    assert targets["target_wind_direction"].iloc[0] == raw["wind_direction"].iloc[24]
    assert targets.iloc[-24:].isna().all().all()
    assert targets.iloc[:-24].notna().all().all()
    assert list(targets.columns) == TARGET_COLUMNS


def test_pipeline_end_to_end_on_gappy_multi_source_data():
    raw = synthetic_raw(300)
    primary = raw.copy()
    primary.loc[primary.index[100:102], ["temperature_c", "aqi"]] = np.nan     # short gap
    primary.loc[primary.index[150:160], "uv_index"] = np.nan                    # long gap
    secondary = raw[["aqi"]].copy()
    frame, status, report = proc.run_pipeline(primary, [secondary], end=raw.index[-1])

    assert len(frame) == len(raw) - 24                                          # warm-up rows dropped
    assert frame["timestamp"].is_unique and frame["timestamp"].is_monotonic_increasing
    assert (frame["timestamp"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert str(frame["timestamp"].dt.tz) == "UTC"
    assert not frame[RAW_METRICS + proc.feature_columns()].isna().any().any()
    assert frame["has_target"].iloc[:-24].all() and not frame["has_target"].iloc[-24:].any()
    assert frame[TARGET_COLUMNS].iloc[-24:].isna().all().all()
    # the AQI gap was filled from the secondary source, the UV gap was imputed
    row = frame.set_index("timestamp").loc[raw.index[100]]
    assert row["fallback_count"] == 1 and row["data_quality_score"] < 100
    assert report["imputed_cells"]["uv_index"] == 10
    assert report["live_rows_without_target"] == 24


# --------------------------------------------------------------------------- storage: local fallback
def test_error_classification():
    assert classify_error(RuntimeError("Hopsworks monthly quota exceeded")) == "quota_or_rate_limit"
    assert classify_error(RuntimeError("compute is frozen: payment required")) == "quota_or_rate_limit"
    assert classify_error(ConnectionError("Max retries exceeded with url")) == "connection"
    assert classify_error(ValueError("schema mismatch")) == "other"


def test_no_api_key_means_local_only(storage, tmp_path, monkeypatch):
    s = Storage(data_dir=tmp_path / "d2", models_dir=tmp_path / "m2")
    assert s.backend == "local" and "HOPSWORKS_API_KEY" in s.disabled_reason


def test_hopsworks_quota_error_falls_back_to_local_without_halting(tmp_path):
    calls = {"factory": 0}
    backend = FakeBackend(fail_on="insert", error=RuntimeError("402 payment required: quota exceeded"))

    def factory():
        calls["factory"] += 1
        return backend

    s = Storage(data_dir=tmp_path / "d", models_dir=tmp_path / "m", hopsworks_factory=factory)
    assert s.backend == "hopsworks"
    frame, _, _ = proc.run_pipeline(synthetic_raw(80))

    first = s.write_features(frame)
    assert first == {"rows": len(frame), "local": True, "hopsworks": False}
    assert s.backend == "local"
    assert s.fallback_events[0]["category"] == "quota_or_rate_limit"

    s.write_features(frame.tail(5))                 # circuit breaker: no more Hopsworks calls
    assert calls["factory"] == 1 and backend.inserts == [] and backend.reads == 0
    stored = s.read_features()
    assert len(stored) == len(frame) and stored["timestamp"].is_monotonic_increasing


def test_connection_failure_on_login_falls_back(tmp_path):
    def factory():
        raise ConnectionError("Max retries exceeded: could not reach c.app.hopsworks.ai")

    s = Storage(data_dir=tmp_path / "d", models_dir=tmp_path / "m", hopsworks_factory=factory)
    frame, _, _ = proc.run_pipeline(synthetic_raw(60))
    assert s.write_features(frame)["local"] is True
    assert s.backend == "local" and s.fallback_events[0]["category"] == "connection"
    assert len(s.read_features()) == len(frame)


def test_healthy_hopsworks_is_mirrored_locally(tmp_path):
    backend = FakeBackend()
    s = Storage(data_dir=tmp_path / "d", models_dir=tmp_path / "m", hopsworks_factory=lambda: backend)
    frame, _, _ = proc.run_pipeline(synthetic_raw(60))
    result = s.write_features(frame)
    assert result["hopsworks"] is True and backend.inserts == [("features", len(frame))]
    assert s.backend == "hopsworks" and s.features_path.exists()


def test_feature_upsert_keeps_latest_values_and_is_sorted(storage):
    frame, _, _ = proc.run_pipeline(synthetic_raw(60))
    storage.write_features(frame)
    updated = frame.tail(3).copy()
    updated["temperature_c"] = 99.0
    storage.write_features(updated)
    out = storage.read_features()
    assert len(out) == len(frame)
    assert (out["temperature_c"].tail(3) == 99.0).all()
    assert out["timestamp"].is_monotonic_increasing and out["timestamp"].is_unique
    window = storage.read_features(start=frame["timestamp"].iloc[-10])
    assert len(window) == 10


def test_log_tables_roundtrip_and_upsert(storage):
    now = pd.Timestamp("2026-06-01 12:00", tz="UTC")
    storage.append_log(
        FORECAST_LEDGER,
        pd.DataFrame(
            {"forecast_time": [now, now], "target_time": [now + pd.Timedelta(hours=24)] * 2,
             "metric": ["aqi", "temperature_c"], "forecast": [150.0, 31.5],
             "model_name": ["ridge", "ridge"], "model_version": ["3", "3"]}
        ),
    )
    storage.append_log(
        AGENT_CALL_LOG,
        pd.DataFrame({"call_id": [new_id()], "timestamp": [now], "agent": ["alert"], "model": ["llama"],
                      "prompt": ["p"], "response": [None], "latency_ms": [812.0], "status": ["failed"],
                      "error": ["timeout"]}),
    )
    event = new_id()
    drift = pd.DataFrame({"event_id": [event], "timestamp": [now], "metric": ["aqi"], "drift_type": ["data"],
                          "score": [0.31], "threshold": [0.25], "action_taken": ["retrain"]})
    storage.append_log(DRIFT_LOG, drift)
    storage.append_log(DRIFT_LOG, drift.assign(score=0.40))                    # same event_id -> replaced

    ledger = storage.read_log(FORECAST_LEDGER)
    assert len(ledger) == 2 and str(ledger["forecast_time"].dt.tz) == "UTC"
    calls = storage.read_log(AGENT_CALL_LOG)
    assert calls["status"].iloc[0] == "failed" and calls["response"].isna().iloc[0]
    log = storage.read_log(DRIFT_LOG)
    assert len(log) == 1 and log["score"].iloc[0] == 0.40
    with pytest.raises(KeyError):
        storage.read_log("nope")


# --------------------------------------------------------------------------- storage: model registry
def test_model_registry_promotes_only_on_lower_validation_rmse(storage, tmp_path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"model")
    kwargs = dict(metric="temperature_c", artifact_path=artifact, val_mae=1.0, val_r2=0.8,
                  train_start=pd.Timestamp("2026-01-01", tz="UTC"), train_end=pd.Timestamp("2026-05-01", tz="UTC"))

    first = storage.register_model(model_family="ridge", val_rmse=2.0, **kwargs)
    worse = storage.register_model(model_family="lstm", val_rmse=2.5, **kwargs)
    equal = storage.register_model(model_family="sarimax", val_rmse=2.0, **kwargs)
    better = storage.register_model(model_family="random_forest", val_rmse=1.5, **kwargs)
    broken = storage.register_model(model_family="mlp", val_rmse=float("nan"), **kwargs)

    assert [first["promoted"], worse["promoted"], equal["promoted"], better["promoted"], broken["promoted"]] == [
        True, False, False, True, False]
    champion = storage.get_champion("temperature_c")
    assert champion["model_family"] == "random_forest" and champion["version"] == 4
    models = storage.list_models("temperature_c")
    assert [m["is_champion"] for m in models] == [False, False, False, True]
    for key in ("metric", "model_family", "val_rmse", "val_mae", "val_r2", "train_start", "train_end", "is_champion"):
        assert key in champion
    assert storage.load_champion_artifact("temperature_c").read_bytes() == b"model"
    assert storage.get_champion("aqi") is None


def test_only_promoted_models_are_pushed_to_hopsworks_registry(tmp_path):
    backend = FakeBackend()
    s = Storage(data_dir=tmp_path / "d", models_dir=tmp_path / "m", hopsworks_factory=lambda: backend)
    artifact = tmp_path / "m.bin"
    artifact.write_bytes(b"x")
    common = dict(metric="aqi", artifact_path=artifact, val_mae=1, val_r2=0.5, train_start="2026-01-01", train_end="2026-02-01")
    s.register_model(model_family="ridge", val_rmse=10.0, **common)
    s.register_model(model_family="lstm", val_rmse=12.0, **common)       # loses: stays local only
    s.register_model(model_family="rf", val_rmse=8.0, **common)
    assert backend.registered == [("aqi", 1), ("aqi", 3)]


# --------------------------------------------------------------------------- ingest entry points
def _install_fake_sources(monkeypatch, raw, now, fail=False):
    weather_cols = [c for c in RAW_METRICS if c != "aqi"]

    def weather(lookback_days=7, session=None):
        if fail:
            raise SourceError("open-meteo down")
        return raw[weather_cols]

    def air(lookback_days=7, session=None):
        if fail:
            raise SourceError("open-meteo down")
        return raw[["aqi"]]

    monkeypatch.setattr(ingest, "_utc_now", lambda: now)
    monkeypatch.setattr(sources, "fetch_open_meteo_weather_live", weather)
    monkeypatch.setattr(sources, "fetch_open_meteo_aq_live", air)
    monkeypatch.setattr(sources, "fetch_secondary_live", lambda ow, aq, session=None: ([], []))


def test_hourly_run_then_total_open_meteo_outage_does_not_halt(storage, monkeypatch):
    now = pd.Timestamp("2026-06-15 12:00", tz="UTC")
    # 8 days of history plus 10 "future" hours that the forecast API would also return
    raw = synthetic_raw(24 * 8 + 10, start=now - pd.Timedelta(hours=24 * 8 - 1))
    _install_fake_sources(monkeypatch, raw, now)

    first = ingest.run_hourly(storage, lookback_days=7, upsert_hours=48, use_secondary=False)
    stored = storage.read_features()
    assert first["rows_written"] == 48 and len(stored) == 48
    assert stored["timestamp"].max() == now                                   # future hours were cut
    assert (stored["data_quality_score"] == 100).all()
    assert int(stored["has_target"].sum()) == 24 and not stored["has_target"].tail(24).any()

    # Next hour: Open-Meteo is completely down and no secondary keys exist.
    later = now + pd.Timedelta(hours=1)
    _install_fake_sources(monkeypatch, raw, later, fail=True)
    second = ingest.run_hourly(storage, lookback_days=7, upsert_hours=48, use_secondary=False)

    assert len(second["source_errors"]) == 2
    assert second["rows_written"] == 1                                          # only the new hour is written
    out = storage.read_features().set_index("timestamp")
    assert out.index.max() == later
    assert out.loc[later, "imputed_count"] == 8                                 # seasonal fill + precip default
    assert out.loc[later, "data_quality_score"] == pytest.approx(28.75, abs=0.1)
    assert out.loc[now, "data_quality_score"] == 100                            # old scores were not overwritten
    assert not out.loc[later, RAW_METRICS].isna().any()


def test_hourly_run_fails_loudly_only_when_there_is_nothing_at_all(storage, monkeypatch):
    now = pd.Timestamp("2026-06-15 12:00", tz="UTC")
    _install_fake_sources(monkeypatch, synthetic_raw(30, start=now - pd.Timedelta(hours=29)), now, fail=True)
    with pytest.raises(SourceError):
        ingest.run_hourly(storage, use_secondary=False)


def test_backfill_builds_targets_and_holds_out_newest_24_rows(storage, monkeypatch):
    end = pd.Timestamp("2026-06-15 12:00", tz="UTC")
    raw = synthetic_raw(24 * 12 + 5, start=end - pd.Timedelta(hours=24 * 12))
    weather_cols = [c for c in RAW_METRICS if c != "aqi"]
    monkeypatch.setattr(ingest, "_utc_now", lambda: end)
    monkeypatch.setattr(sources, "fetch_open_meteo_weather_history", lambda s, e, **k: raw[weather_cols])
    monkeypatch.setattr(sources, "fetch_open_meteo_aq_history", lambda s, e, **k: raw[["aqi"]])
    monkeypatch.setattr(sources, "fetch_open_meteo_weather_live", lambda lookback_days=7, session=None: raw[weather_cols])
    monkeypatch.setattr(sources, "fetch_open_meteo_aq_live", lambda lookback_days=7, session=None: raw[["aqi"]])

    summary = ingest.run_backfill(storage, days=10, use_secondary=False)
    stored = storage.read_features()

    assert len(stored) == 10 * 24 + 1 - 24                                      # 241 hours minus 24h warm-up
    assert summary["live_rows_without_target"] == 24 and summary["rows_with_target"] == len(stored) - 24
    assert stored["timestamp"].max() == end and stored["timestamp"].min() == end - pd.Timedelta(hours=216)
    assert stored.loc[stored["has_target"], TARGET_COLUMNS].notna().all().all()
    assert stored.loc[~stored["has_target"], TARGET_COLUMNS].isna().all().all()
    idx = stored.set_index("timestamp")
    t = idx.index[20]
    assert idx.loc[t, "target_temperature_c"] == idx.loc[t + pd.Timedelta(hours=24), "temperature_c"]


def test_cli_parser_supports_required_flags():
    args = ingest.build_parser().parse_args(["--mode", "backfill", "--days", "365"])
    assert (args.mode, args.days) == ("backfill", 365)
    args = ingest.build_parser().parse_args(["--mode", "hourly", "--local-only", "--no-secondary"])
    assert args.mode == "hourly" and args.local_only and args.no_secondary
