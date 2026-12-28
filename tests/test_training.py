"""Phase 2 tests: chronological split + embargo, scaler isolation, naive baseline, circular wind,
champion promotion, SARIMAX causality, and SHAP/LIME/EDA artefact generation.

Everything runs offline on a small synthetic hourly series.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src import config
from src.ingestion import processing as proc
from src.training import common, eda, explain, train
from src.training.common import (
    FeatureScaler,
    TARGET_SPECS,
    chronological_split,
    circular_diff,
    feature_columns,
    naive_baseline,
    regression_metrics,
    to_degrees,
    truth_in_units,
)
from src.training.models import (
    FAMILY_CLASSICAL,
    FAMILY_DEEP,
    FAMILY_STATISTICAL,
    RandomForestForecaster,
    SarimaxForecaster,
    TorchMLPForecaster,
    build_forecaster,
    load_forecaster,
)
from src.utils.storage import Storage

HOURS = 24 * 60          # 60 days of hourly data
VAL_DAYS = 7


# --------------------------------------------------------------------------- fixtures
def synthetic_raw(hours=HOURS, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(hours)
    index = pd.date_range("2026-01-01 00:00", periods=hours, freq="h", tz="UTC", name="timestamp")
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


@pytest.fixture(scope="module")
def frame():
    built, _, _ = proc.run_pipeline(synthetic_raw())
    return common.add_circular_targets(built.sort_values("timestamp").reset_index(drop=True))


@pytest.fixture(scope="module")
def split(frame):
    return chronological_split(frame, val_days=VAL_DAYS, gap_hours=24, min_train_rows=200)


@pytest.fixture
def storage(tmp_path):
    return Storage(data_dir=tmp_path / "data", models_dir=tmp_path / "models", force_local=True)


# --------------------------------------------------------------------------- split + embargo
def test_split_is_chronological_with_24h_embargo(split):
    assert split.info["shuffled"] is False
    assert split.train["timestamp"].is_monotonic_increasing and split.val["timestamp"].is_monotonic_increasing
    # the last training row's target (t + 24h) must still be older than the first validation row
    assert split.train["timestamp"].max() + pd.Timedelta(hours=24) < split.val["timestamp"].min()
    assert set(split.train["timestamp"]).isdisjoint(set(split.val["timestamp"]))


def test_validation_is_the_newest_labelled_window_and_live_rows_are_never_trained_on(frame, split):
    labelled_max = frame.loc[frame["has_target"], "timestamp"].max()
    assert split.val["timestamp"].max() == labelled_max
    assert split.val["timestamp"].min() == labelled_max - pd.Timedelta(days=VAL_DAYS) + pd.Timedelta(hours=1)
    assert len(split.val) == VAL_DAYS * 24
    assert len(split.live) == config.HORIZON_HOURS and not split.live["has_target"].any()
    assert split.train["has_target"].all() and split.val["has_target"].all()
    assert split.live["timestamp"].min() > split.val["timestamp"].max()


def test_split_ignores_row_order_and_rejects_tiny_history(frame):
    shuffled = frame.sample(frac=1.0, random_state=1)
    a = chronological_split(shuffled, val_days=VAL_DAYS, min_train_rows=200)
    b = chronological_split(frame, val_days=VAL_DAYS, min_train_rows=200)
    assert a.train["timestamp"].equals(b.train["timestamp"]) and a.val["timestamp"].equals(b.val["timestamp"])
    with pytest.raises(ValueError):
        chronological_split(frame.iloc[:300], val_days=VAL_DAYS, min_train_rows=500)


def test_targets_are_not_model_inputs(frame):
    cols = feature_columns(frame)
    assert not any(c.startswith(config.TARGET_PREFIX) for c in cols)
    assert "wind_direction" not in cols and {"wind_dir_sin", "wind_dir_cos"} <= set(cols)
    assert "data_quality_score" not in cols and "has_target" not in cols


# --------------------------------------------------------------------------- scaler isolation
def test_scaler_is_fitted_on_training_rows_only(split):
    cols = ["aqi", "temperature_c"]
    shifted_val = split.val.copy()
    shifted_val[cols] = shifted_val[cols] + 1000.0              # a val window that would wreck a leaky scaler
    scaler = FeatureScaler().fit(split.train, cols)
    assert np.allclose(scaler.mean_, split.train[cols].mean().to_numpy())
    before = (scaler.mean_.copy(), scaler.scale_.copy())
    out = scaler.transform(shifted_val)
    assert out.mean() > 50                                       # val is far from train, as expected
    assert np.array_equal(before[0], scaler.mean_) and np.array_equal(before[1], scaler.scale_)


def test_scaler_state_roundtrip_and_missing_values(split):
    cols = ["aqi", "uv_index"]
    scaler = FeatureScaler().fit(split.train, cols)
    clone = FeatureScaler.from_state(json.loads(json.dumps(scaler.state())))
    row = split.val[cols].iloc[:3].copy()
    row.iloc[0, 0] = np.nan
    assert np.allclose(scaler.transform(row), clone.transform(row))
    assert scaler.transform(row)[0, 0] == pytest.approx(0.0)    # NaN becomes the training mean


def test_mlp_scaler_never_sees_validation_rows(split):
    pytest.importorskip("torch")
    features = feature_columns(split.train)
    model = TorchMLPForecaster(epochs=2).fit(split.train, TARGET_SPECS["aqi"], features)
    assert np.allclose(model.scaler.mean_, split.train[features].mean().to_numpy())
    assert not np.allclose(model.scaler.mean_, pd.concat([split.train, split.val])[features].mean().to_numpy())


# --------------------------------------------------------------------------- naive baseline
def test_naive_baseline_is_value_at_t_for_t_plus_24(split):
    spec = TARGET_SPECS["temperature_c"]
    pred = naive_baseline(spec, split.val)
    assert np.array_equal(pred, split.val["temperature_c"].to_numpy())
    truth = truth_in_units(spec, split.val)
    expected = float(np.sqrt(np.mean((truth - pred) ** 2)))
    assert regression_metrics(truth, pred)["rmse"] == pytest.approx(expected)


def test_naive_target_alignment_is_exactly_24_hours(frame):
    labelled = frame[frame["has_target"]].set_index("timestamp")
    by_time = frame.set_index("timestamp")["temperature_c"]
    future = by_time.reindex(labelled.index + pd.Timedelta(hours=24)).to_numpy()
    assert np.allclose(labelled["target_temperature_c"].to_numpy(), future)


def test_metrics_report_rmse_mae_r2():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    m = regression_metrics(y, y + 1.0)
    assert m["rmse"] == pytest.approx(1.0) and m["mae"] == pytest.approx(1.0) and m["r2"] < 1.0
    assert regression_metrics(y, y)["r2"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- circular wind
def test_wind_direction_reconstruction_roundtrip():
    degrees = np.array([0.0, 1.0, 90.0, 179.5, 180.0, 270.0, 359.0])
    radians = np.deg2rad(degrees)
    back = to_degrees(np.sin(radians), np.cos(radians))
    assert np.allclose(circular_diff(back, degrees), 0.0, atol=1e-9)
    assert back.min() >= 0.0 and back.max() < 360.0


def test_circular_difference_wraps_around_north():
    assert circular_diff(np.array([350.0]), np.array([10.0]))[0] == pytest.approx(-20.0)
    assert circular_diff(np.array([10.0]), np.array([350.0]))[0] == pytest.approx(20.0)
    m = regression_metrics(np.array([1.0, 359.0]), np.array([359.0, 1.0]), circular=True)
    assert m["rmse"] == pytest.approx(2.0) and m["mae"] == pytest.approx(2.0)   # not ~358


def test_wind_targets_are_sin_cos_pair_and_unit_length(frame):
    spec = TARGET_SPECS["wind_direction"]
    assert spec.circular and spec.n_outputs == 2
    ok = frame[frame["has_target"]]
    norm = np.hypot(ok[common.WIND_SIN_TARGET], ok[common.WIND_COS_TARGET])
    assert np.allclose(norm, 1.0)
    truth = truth_in_units(spec, ok)
    assert (truth >= 0).all() and (truth < 360).all()


# --------------------------------------------------------------------------- promotion rule
def test_decide_promotion_rules():
    assert train.decide_promotion(8.0, 10.0, None)[0] is True
    assert train.decide_promotion(8.0, 10.0, 9.0)[0] is True
    assert train.decide_promotion(11.0, 10.0, None)[0] is False       # worse than naive
    assert train.decide_promotion(10.0, 10.0, None)[0] is False       # a tie is not an improvement
    assert train.decide_promotion(9.5, 10.0, 9.0)[0] is False         # beats naive, loses to champion
    assert train.decide_promotion(float("nan"), 10.0, None)[0] is False


def _artifact(tmp_path, name="m.bin"):
    path = tmp_path / name
    path.write_bytes(b"model")
    return path


def test_registry_rejects_worse_challenger_and_keeps_champion(storage, tmp_path):
    kwargs = dict(metric="aqi", model_family=FAMILY_CLASSICAL, artifact_path=_artifact(tmp_path),
                  val_mae=1.0, val_r2=0.5, train_start="2026-01-01", train_end="2026-02-01")
    first = storage.register_model(val_rmse=10.0, champion_rmse=None, **kwargs)
    assert first["promoted"] is True and storage.get_champion("aqi")["val_rmse"] == 10.0

    worse = storage.register_model(val_rmse=12.0, champion_rmse=10.0, **kwargs)
    assert worse["promoted"] is False
    assert storage.get_champion("aqi")["val_rmse"] == 10.0              # champion untouched

    better = storage.register_model(val_rmse=8.0, champion_rmse=10.0, **kwargs)
    assert better["promoted"] is True and storage.get_champion("aqi")["val_rmse"] == 8.0
    assert storage.load_champion_artifact("aqi").exists()


def test_registry_refuses_non_finite_rmse(storage, tmp_path):
    out = storage.register_model("aqi", FAMILY_CLASSICAL, _artifact(tmp_path), float("nan"), 1.0, 0.0,
                                 "2026-01-01", "2026-02-01")
    assert out["promoted"] is False and storage.get_champion("aqi") is None


def test_training_run_promotes_only_what_beats_naive_and_champion(frame, storage, tmp_path):
    kw = dict(frame=frame, metrics=["temperature_c"], families=[FAMILY_CLASSICAL], val_days=VAL_DAYS,
              report_dir=tmp_path / "report", register=True, storage=storage)
    first = train.run_training(**kw)
    decision = first["decisions"][0]
    assert decision["promoted"] is True and decision["serving"] == "champion"
    assert (tmp_path / "report" / "model_benchmarks.csv").exists()
    assert (tmp_path / "report" / "model_benchmarks.json").exists()
    bench = pd.read_csv(tmp_path / "report" / "model_benchmarks.csv")
    assert {"naive_persistence_24h", FAMILY_CLASSICAL} <= set(bench["model"])
    assert {"val_rmse", "val_mae", "val_r2"} <= set(bench.columns)

    # same data, same seed: the challenger ties the champion, so it must NOT replace it
    second = train.run_training(**kw)
    assert second["decisions"][0]["promoted"] is False
    assert len(storage.list_models("temperature_c")) == 1


# --------------------------------------------------------------------------- models
def test_random_forest_save_load_roundtrip(split, tmp_path):
    features = feature_columns(split.train)
    spec = TARGET_SPECS["temperature_c"]
    model = RandomForestForecaster(n_estimators=10, max_depth=6).fit(split.train, spec, features)
    path = model.save(tmp_path / "rf.joblib")
    clone = load_forecaster(path, FAMILY_CLASSICAL)
    assert np.allclose(model.predict(split.val), clone.predict(split.val))


def test_mlp_save_load_roundtrip_and_wind_output_shape(split, tmp_path):
    pytest.importorskip("torch")
    features = feature_columns(split.train)
    spec = TARGET_SPECS["wind_direction"]
    model = TorchMLPForecaster(epochs=3).fit(split.train, spec, features)
    raw = model.predict(split.val)
    assert raw.shape == (len(split.val), 2)
    clone = load_forecaster(model.save(tmp_path / "mlp.pt"), FAMILY_DEEP)
    assert np.allclose(raw, clone.predict(split.val), atol=1e-5)


def test_sarimax_forecast_never_uses_the_future(frame, split):
    """The 24h forecast issued at time t may depend only on data up to t."""
    spec = TARGET_SPECS["temperature_c"]
    model = SarimaxForecaster().fit(split.train, spec, feature_columns(frame))
    cut = split.val["timestamp"].iloc[len(split.val) // 2]
    base = model.predict(split.val, frame)

    tampered = frame.copy()
    after = tampered["timestamp"] > cut
    tampered.loc[after, "temperature_c"] = tampered.loc[after, "temperature_c"] + 50.0   # rewrite the future
    changed = model.predict(split.val, tampered)

    before = (split.val["timestamp"] <= cut).to_numpy()
    assert np.allclose(base[before], changed[before])
    assert not np.allclose(base[~before], changed[~before])


def test_family_factory_covers_all_three_families():
    assert {type(build_forecaster(f)).__name__ for f in (FAMILY_STATISTICAL, FAMILY_CLASSICAL, FAMILY_DEEP)} == {
        "SarimaxForecaster", "RandomForestForecaster", "TorchMLPForecaster"}


# --------------------------------------------------------------------------- explainability
def _explain(metric, forecaster, family, frame, split, tmp_path):
    return explain.explain_metric(metric, forecaster, family, frame, split, tmp_path / "xai",
                                  n_explain=12, n_background=15, lime_samples=150)


def _assert_artifacts(result, n_outputs):
    for path in result["figures"].values():
        assert __import__("pathlib").Path(path).stat().st_size > 2000
    assert len(result["global_top"]) > 0 and result["global_top"][0]["mean_abs_shap"] >= 0
    assert len(result["live_forecast"]) == 1                              # final units (wind: one angle)
    assert len(result["outputs"]) == n_outputs
    assert all(len(v) > 0 for v in result["local_shap_top"].values())
    assert all(len(v) > 0 for v in result["local_lime_top"].values())
    assert abs(sum(result["global_by_group_pct"].values()) - 100.0) < 1e-6
    json.dumps(result)                                                   # must be JSON-serialisable


def test_shap_and_lime_for_random_forest(frame, split, tmp_path):
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    features = feature_columns(frame)
    model = RandomForestForecaster(n_estimators=15, max_depth=6).fit(split.train, TARGET_SPECS["uv_index"], features)
    result = _explain("uv_index", model, FAMILY_CLASSICAL, frame, split, tmp_path)
    _assert_artifacts(result, 1)
    # UV tomorrow is driven by today's UV and the clock, not by e.g. wind speed
    top = [d["feature"] for d in result["global_top"][:5]]
    assert any(f.startswith(("uv_index", "hour_")) for f in top)


def test_shap_is_additive_for_the_tree_model(frame, split):
    shap = pytest.importorskip("shap")
    features = feature_columns(frame)
    model = RandomForestForecaster(n_estimators=10, max_depth=5).fit(split.train, TARGET_SPECS["temperature_c"], features)
    x = split.val[features].iloc[:8].to_numpy(dtype=float)
    ex = shap.TreeExplainer(model.model)
    values = explain.as_output_array(ex.shap_values(x, check_additivity=False))
    total = values.sum(axis=1)[:, 0] + float(np.atleast_1d(ex.expected_value)[0])
    assert np.allclose(total, model.model.predict(x), atol=1e-6)


def test_shap_for_mlp_and_wind_direction_two_outputs(frame, split, tmp_path):
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    pytest.importorskip("torch")
    features = feature_columns(frame)
    model = TorchMLPForecaster(epochs=3).fit(split.train, TARGET_SPECS["wind_direction"], features)
    result = _explain("wind_direction", model, FAMILY_DEEP, frame, split, tmp_path)
    _assert_artifacts(result, 2)
    assert len(result["outputs"]) == 2 and "sin" in result["outputs"][0]


def test_sarimax_is_explained_through_a_surrogate_with_reported_fidelity(frame, split, tmp_path):
    pytest.importorskip("shap")
    pytest.importorskip("lime")
    features = feature_columns(frame)
    model = SarimaxForecaster().fit(split.train, TARGET_SPECS["temperature_c"], features)
    result = _explain("temperature_c", model, FAMILY_STATISTICAL, frame, split, tmp_path)
    _assert_artifacts(result, 1)
    assert result["surrogate_fidelity_r2"] is not None and result["surrogate_fidelity_r2"] <= 1.0
    assert "surrogate" in result["explained_model"]


def test_run_explain_skips_metrics_without_a_champion(frame, storage, tmp_path):
    pytest.importorskip("shap")
    storage.write_features(frame)
    report = explain.run_explain(storage, ["aqi"], tmp_path / "xai", tmp_path / "xai.json",
                                 n_explain=5, n_background=5, lime_samples=50, val_days=VAL_DAYS)
    assert "aqi" in report["skipped"] and report["metrics"] == {}
    assert (tmp_path / "xai.json").exists()


# --------------------------------------------------------------------------- EDA
def test_eda_writes_figures_and_summary(frame, tmp_path):
    summary = eda.run_eda(frame, tmp_path / "eda", tmp_path / "eda_summary.json")
    assert len(summary["figures"]) == 8
    for path in summary["figures"].values():
        assert __import__("pathlib").Path(path).stat().st_size > 2000
    saved = json.loads((tmp_path / "eda_summary.json").read_text())
    assert set(saved["metrics"]) == set(config.RAW_METRICS)
    assert saved["coverage"]["duplicate_timestamps"] == 0 and saved["quality"]["mean_quality"] == pytest.approx(100.0)
    assert 0.0 <= saved["metrics"]["wind_direction"]["circular_mean_deg"] < 360.0
    assert saved["metrics"]["uv_index"]["diurnal_peak_hour_utc"] in range(10, 15)


def test_eda_circular_mean_handles_wraparound():
    out = eda.circular_summary(pd.Series([350.0, 10.0]))
    assert min(out["circular_mean_deg"], 360 - out["circular_mean_deg"]) < 1e-6   # ~0/360, not 180
    assert out["resultant_length"] > 0.98


def test_eda_outliers_are_counted_not_removed():
    s = pd.Series([1.0] * 50 + [100.0])
    out = eda.iqr_outliers(s)
    assert out["n"] == 1 and out["pct"] == pytest.approx(100 / 51)
