"""Phase 4 tests: dashboard data layer, what-if simulator isolation, grounded Q&A, optional Hopsworks
read, and an end-to-end render of the Streamlit app (empty repo and populated repo).

Everything runs offline: Groq is replaced by scripted transports (see tests/test_agents.py).
"""
import hashlib
import json
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest

from src.agents import judge, rules, writers
from src.agents.graph import run_pipeline
from src.agents.llm import GroqClient
from src.dashboard import data as D
from src.dashboard import qa, simulator
from src.ingestion import processing as proc
from src.utils.storage import Storage
from tests.test_agents import (AQI_FORECAST, CALM, FakeServerError, Script, client_for, good_alert, routed)
from tests.test_training import synthetic_raw

NOW = pd.Timestamp("2026-06-10 12:00", tz="UTC")


# ============================================================================= fixtures
@pytest.fixture(scope="module")
def features_frame():
    built, _, _ = proc.run_pipeline(synthetic_raw(hours=24 * 40, seed=5))
    return built.sort_values("timestamp").reset_index(drop=True)


@pytest.fixture(scope="module")
def repo(tmp_path_factory, features_frame):
    """A repo-like folder produced by three real pipeline runs: a naive forecast, a Groq alert, and a
    Groq outage that forces the template fallback."""
    root = tmp_path_factory.mktemp("repo")
    store = Storage(data_dir=root / "data", models_dir=root / "models", force_local=True)
    store.write_features(features_frame)
    issue = features_frame["timestamp"].max()
    out = store.data_dir / "agent_outputs.json"

    run_pipeline(store, GroqClient(enabled=False), mode="hourly", now=issue + pd.Timedelta(minutes=45), outputs_path=out)
    run_pipeline(store, GroqClient(enabled=False), mode="hourly", now=issue + pd.Timedelta(hours=1),
                 forecast_override=CALM, outputs_path=out)                      # clears the first alert
    ok_client, _ = client_for(routed(good_alert()), "Poor air today. The US AQI is forecast at 145.")
    run_pipeline(store, ok_client, mode="hourly", now=issue + pd.Timedelta(hours=2), forecast_override=AQI_FORECAST,
                 outputs_path=out)
    bad_client, _ = client_for(FakeServerError("503 unavailable"))
    run_pipeline(store, bad_client, mode="hourly", now=issue + pd.Timedelta(hours=3),
                 forecast_override={**CALM, "aqi": 250}, outputs_path=out)

    report = root / "report"
    (report / "figures" / "eda").mkdir(parents=True)
    (report / "eda_summary.json").write_text(json.dumps({
        "coverage": {"rows": 960, "missing_hours": 0}, "quality": {"mean_quality": 100.0, "hours_below_100": 0,
                                                                     "imputed_cells": 0},
        "metrics": {"aqi": {"mean": 115.2, "std": 31.3, "median": 111, "p05": 69, "p95": 165, "skew": 0.3,
                            "diurnal_peak_hour_utc": 13, "adf_pvalue": 0.01, "outliers_iqr": {"pct": 0.0}}}}))
    pd.DataFrame([
        {"metric": "aqi", "model": "naive_persistence_24h", "kind": "baseline", "val_rmse": 27.2, "val_r2": -0.2,
         "rmse_improvement_vs_naive_pct": 0.0},
        {"metric": "aqi", "model": "classical_random_forest", "kind": "model", "val_rmse": 22.8, "val_r2": 0.16,
         "rmse_improvement_vs_naive_pct": 16.0}]).to_csv(report / "model_benchmarks.csv", index=False)
    return D.Paths(data=root / "data", report=report, models=root / "models")


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ============================================================================= helpers and loaders
def test_circular_difference_and_formatting_helpers():
    assert D.circular_diff(10, 350) == pytest.approx(20)
    assert D.circular_diff(350, 10) == pytest.approx(-20)
    assert D.compass_point(0) == "N" and D.compass_point(272) == "W" and D.compass_point(359) == "N"
    assert D.fmt_value("aqi", 143.4) == "143 AQI" and D.fmt_value("temperature_c", 13.14) == "13.1 °C"
    assert D.fmt_value("wind_direction", 272) == "272° W" and D.fmt_value("uv_index", float("nan")) == "—"
    assert [D.aqi_category(v)[0] for v in (30, 80, 143, 180, 250, 400)] == [
        "Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]


def test_every_loader_survives_a_missing_repo(tmp_path):
    empty = D.Paths(data=tmp_path / "nope", report=tmp_path / "nada", models=tmp_path / "none")
    assert D.load_outputs(empty) == {} and D.load_eda_summary(empty) == {} and D.load_explainability(empty) == {}
    assert D.load_features(empty).empty and D.load_history(empty).empty and D.load_benchmarks(empty).empty
    for name in D.TABLE_COLUMNS:
        frame = D.load_table(name, empty)
        assert frame.empty and list(frame.columns) == D.TABLE_COLUMNS[name]
    assert D.model_versions(empty).empty and D.forecast_cards({}, D.load_features(empty))[0]["forecast"] is None
    summary = D.ops_summary(empty)
    assert summary["alerts_fired"] == 0 and summary["llm_calls"] == 0 and summary["hourly_forecast_runs"] == 0


def test_loading_never_modifies_the_production_files(repo):
    files = [repo.outputs, repo.history, repo.db, repo.features]
    before = [sha(f) for f in files]
    D.ops_summary(repo)
    for name in D.TABLE_COLUMNS:
        D.load_table(name, repo)
    assert before == [sha(f) for f in files]
    con = sqlite3.connect(f"{repo.db.resolve().as_uri()}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM forecast_ledger")                  # the read-only handle cannot write
    con.close()


def test_forecast_cards_hazards_and_quality_from_a_real_run(repo):
    outputs, features = D.load_outputs(repo), D.load_features(repo)
    cards = D.forecast_cards(outputs, features)
    assert [c["metric"] for c in cards] == D.METRICS and all(c["forecast"] is not None for c in cards)
    aqi = cards[0]
    assert aqi["forecast"] == pytest.approx(250) or aqi["severity"] in ("severe", None)
    assert D.hazard_severity_by_metric(outputs).get("aqi") == "severe"
    wind = next(c for c in cards if c["metric"] == "wind_direction")
    assert -180 <= wind["delta"] < 180
    quality = D.data_quality_summary(features, D.load_eda_summary(repo))
    assert quality["latest"] is not None and quality["year_mean"] == 100.0
    fresh = D.freshness(features, now=features["timestamp"].max() + pd.Timedelta(hours=2))
    assert fresh["status"] == "live"
    assert D.freshness(features, now=features["timestamp"].max() + pd.Timedelta(hours=5))["status"] == "delayed"
    assert D.freshness(features, now=features["timestamp"].max() + pd.Timedelta(days=2))["status"] == "stale"
    assert D.freshness(D.load_features(D.Paths(data=repo.data / "x")), now=NOW)["status"] == "no data"


def test_ops_summary_counts_alerts_failures_and_fallbacks(repo):
    ops = D.ops_summary(repo)
    assert ops["hourly_forecast_runs"] == 1
    assert ops["alerts_fired"] == 3 and ops["alerts_from_llm"] == 1 and ops["alerts_from_template"] == 2
    assert ops["llm_failed"] >= 3 and ops["llm_failure_rate_pct"] > 0 and "server_error" in ops["llm_by_status"]
    assert ops["alert_quality_n"] >= 1 and ops["alert_quality_mean"] >= judge.PASS_SCORE
    assert ops["reports_written"] >= 2
    alerts = D.alerts_frame(D.load_history(repo))
    assert list(alerts["source"]) == ["template", "llm", "template"]            # newest first
    llm = D.llm_summary(D.load_table("agent_call_log", repo))
    assert llm["calls"] == ops["llm_calls"] and set(llm["by_agent"]["agent"]) >= {"alert_agent", "alert_judge"}
    drift = D.drift_summary(D.load_table("drift_log", repo))
    assert drift["events"] == ops["drift_events"]


def test_matured_forecasts_are_joined_to_actuals_and_scored_against_naive():
    times = pd.date_range("2026-06-01", periods=80, freq="h", tz="UTC")
    features = pd.DataFrame({"timestamp": times[:60], **{m: 10.0 for m in D.METRICS}})
    features.loc[features["timestamp"] == times[30], "aqi"] = 20.0       # actual at the target hour
    ledger = pd.DataFrame([{"forecast_time": times[6], "target_time": times[30], "metric": "aqi", "forecast": 18.0,
                            "model_name": "m", "model_version": "1"},
                           {"forecast_time": times[40], "target_time": times[64], "metric": "aqi", "forecast": 5.0,
                            "model_name": "m", "model_version": "1"}])        # target not observed yet
    matured = D.matured_forecasts(ledger, features)
    assert len(matured) == 1 and matured["actual"].iloc[0] == 20.0 and matured["error"].iloc[0] == -2.0
    assert matured["naive_error"].iloc[0] == -10.0                            # naive said 10, actual 20
    skill = D.live_skill(matured).iloc[0]
    assert skill["rmse"] == 2.0 and skill["naive_rmse"] == 10.0 and skill["improvement_pct"] == pytest.approx(80.0)
    assert D.matured_forecasts(ledger.iloc[0:0], features).empty


def test_wind_direction_errors_wrap_around_the_compass():
    times = pd.date_range("2026-06-01", periods=30, freq="h", tz="UTC")
    features = pd.DataFrame({"timestamp": times, **{m: 1.0 for m in D.METRICS}})
    features["wind_direction"] = 350.0
    features.loc[features["timestamp"] == times[26], "wind_direction"] = 10.0
    ledger = pd.DataFrame([{"forecast_time": times[2], "target_time": times[26], "metric": "wind_direction",
                            "forecast": 350.0, "model_name": "m", "model_version": "1"}])
    assert D.matured_forecasts(ledger, features)["error"].iloc[0] == pytest.approx(-20.0)   # not 340


def test_model_registry_versions_and_champions(tmp_path):
    for version, champion, rmse in ((1, False, 10.66), (2, True, 10.65)):
        folder = tmp_path / "models" / "humidity_pct" / f"v{version}"
        folder.mkdir(parents=True)
        (folder / "metadata.json").write_text(json.dumps({
            "version": version, "model_family": "classical_random_forest", "val_rmse": rmse, "is_champion": champion,
            "registered_at": "2026-12-28T09:54:49+00:00"}))
    paths = D.Paths(data=tmp_path, report=tmp_path, models=tmp_path / "models")
    versions = D.model_versions(paths)
    assert list(versions["version"]) == [1, 2] and list(versions["champion"]) == [False, True]


# ============================================================================= simulator
@pytest.mark.parametrize("preset,expected", [
    ("Calm day", set()), ("Smog episode", {"air_quality"}), ("Heatwave", {"heat", "uv"}), ("Cold snap", {"cold"}),
    ("Cloudburst", {"heavy_rain", "rain_likely", "high_humidity"}), ("Storm winds", {"wind", "heavy_rain"}),
])
def test_every_preset_triggers_the_hazards_it_advertises(preset, expected):
    ids = {h.hazard_id for h in simulator.preview_hazards(simulator.PRESETS[preset])}
    assert expected <= ids and (expected or not ids)


def test_slider_defaults_use_the_live_forecast_and_stay_inside_the_slider_range():
    defaults = simulator.slider_defaults({"forecast": {"aqi": 600.0, "temperature_c": 13.14, "wind_speed": 1.85}})
    assert defaults["aqi"] == 500.0 and defaults["temperature_c"] == 13.0 and defaults["wind_speed"] == 2.0
    assert simulator.slider_defaults({})["aqi"] == simulator.SLIDER_BY_KEY["aqi"].default


def test_simulation_runs_the_real_graph_and_leaves_production_untouched(repo):
    before = {p.name: sha(p) for p in (repo.outputs, repo.history, repo.db, repo.features)}
    client, script = client_for(routed(good_alert()), "Poor air today. The US AQI is forecast at 145.")
    state = simulator.simulate({"aqi": 145, "temperature_c": 22.0}, client, repo)
    summary = simulator.summarise(state)
    assert summary["source"] == "llm" and summary["quality"] >= judge.PASS_SCORE
    assert {h["hazard_id"] for h in summary["hazards"]} == {"air_quality"} and summary["report"]
    assert state["isolation"]["untouched"] and state["isolation"]["persisted"] == {
        "ledger": 0, "agent_call_log": 0, "drift_log": 0, "outputs": False}
    assert {p.name: sha(p) for p in (repo.outputs, repo.history, repo.db, repo.features)} == before
    assert {"alert_agent", "alert_judge", "report_agent"} <= set(state["calls"]["agent"])    # in memory only
    assert len(script.calls) == 3


def test_simulation_with_groq_down_publishes_the_template_and_still_isolates(repo):
    client, _ = client_for(FakeServerError("503"))
    state = simulator.simulate(simulator.PRESETS["Smog episode"], client, repo)
    summary = simulator.summarise(state)
    assert summary["source"] == "template" and set(summary["texts"]) == set(rules.AUDIENCES)
    assert "Groq" in summary["reason"] and state["isolation"]["untouched"]
    assert (state["calls"]["status"] == "server_error").any()


def test_simulation_of_a_mild_day_drafts_an_all_clear_and_a_disabled_client_is_safe(repo):
    ok, _ = client_for(routed(json.dumps({
        "public": "No hazards are forecast. Enjoy normal activities.",
        "sensitive_groups": "No hazards are forecast, so normal routines are fine.",
        "outdoor_workers": "No hazards are forecast, so normal outdoor work can continue."})))
    calm = simulator.simulate(simulator.PRESETS["Calm day"], ok, repo)
    assert simulator.summarise(calm)["hazards"] == [] and calm["isolation"]["untouched"]
    off = simulator.simulate(simulator.PRESETS["Heatwave"], GroqClient(enabled=False), repo)
    assert simulator.summarise(off)["source"] == "template" and off["isolation"]["untouched"]


# ============================================================================= weekday grounding (agents)
def test_reports_and_alerts_that_name_the_wrong_weekday_are_rejected():
    target = pd.Timestamp("2026-12-29 09:00", tz="UTC")                      # a Tuesday
    hazards = rules.evaluate_forecast(AQI_FORECAST)
    wrong = "Poor air on Friday: the US AQI is forecast at 145 AQI."
    right = "Poor air on Tuesday: the US AQI is forecast at 145 AQI."
    assert judge.audit_report(wrong, AQI_FORECAST, hazards, target)["passed"] is False
    assert judge.audit_report(wrong, AQI_FORECAST, hazards, target)["ungrounded_numbers"] == ["weekday:friday"]
    assert judge.audit_report(right, AQI_FORECAST, hazards, target)["passed"] is True
    assert judge.audit_report(wrong, AQI_FORECAST, hazards)["passed"] is True       # unknown date: nothing to check
    alert = {a: f"Air quality of 145 AQI on {'Friday' if a == 'public' else 'Tuesday'}." for a in rules.AUDIENCES}
    result = judge.audit_alert(alert, AQI_FORECAST, hazards, target_time=target)
    assert not result.passed and result.ungrounded_numbers[0]["number"] == "weekday:friday"
    late = pd.Timestamp("2026-12-29 22:00", tz="UTC")                        # 03:00 PKT on Wednesday
    assert judge.allowed_weekdays(late) == {"tuesday", "wednesday"}


def test_the_prompt_facts_carry_the_forecast_weekday():
    facts = writers._facts_block(AQI_FORECAST, rules.evaluate_forecast(AQI_FORECAST),
                                 pd.Timestamp("2026-12-29 09:00", tz="UTC"))
    assert "Forecast valid for: Tuesday 2026-12-29 09:00 UTC (14:00 PKT)" in facts


# ============================================================================= Q&A
def qa_inputs(repo):
    outputs, features = D.load_outputs(repo), D.load_features(repo)
    cards = D.forecast_cards(outputs, features)
    return outputs, cards, D.data_quality_summary(features, D.load_eda_summary(repo)), D.load_eda_summary(repo)


def test_context_contains_forecast_hazards_and_eda_numbers(repo):
    outputs, cards, quality, eda = qa_inputs(repo)
    context = qa.build_context(outputs, cards, quality, eda)
    assert "HAZARD Air quality (severe)" in context and "valid for" in context and "past year" in context


def test_deterministic_answers_cover_every_topic(repo):
    outputs, cards, quality, _ = qa_inputs(repo)
    for question in ("how is the air quality", "temperature tomorrow", "will it rain", "how humid", "uv exposure",
                     "wind", "any alerts", "which model", "data quality", "tell me everything"):
        assert qa.deterministic_answer(question, outputs, cards, quality).strip()
    assert "no forecast" in qa.deterministic_answer("hi", {}, D.forecast_cards({}, pd.DataFrame()), {}).lower()


def test_llm_answer_is_used_when_it_is_grounded(repo):
    outputs, cards, quality, eda = qa_inputs(repo)
    aqi = round(outputs["forecast"]["aqi"])
    client, _ = client_for(f"The air quality index is forecast at {aqi} AQI, so keep outdoor effort light.")
    result = qa.answer_question("How is the air?", outputs, cards, quality, eda, client)
    assert result["source"] == "llm" and str(aqi) in result["answer"]


def test_ungrounded_numbers_wrong_weekday_and_groq_failures_fall_back(repo):
    outputs, cards, quality, eda = qa_inputs(repo)
    invented, _ = client_for("Tomorrow will reach 41 degrees with an AQI of 999.")
    bad = qa.answer_question("How hot?", outputs, cards, quality, eda, invented)
    assert bad["source"] == "fallback" and bad["status"] == "ungrounded"
    weekday = pd.to_datetime(outputs["target_time"], utc=True)
    other = "Monday" if f"{weekday:%A}" != "Monday" else "Tuesday"
    wrong, _ = client_for(f"On {other} the air quality is moderate.")
    assert qa.answer_question("Air?", outputs, cards, quality, eda, wrong)["source"] == "fallback"
    down, _ = client_for(FakeServerError("503"))
    failed = qa.answer_question("Air?", outputs, cards, quality, eda, down)
    assert failed["source"] == "fallback" and failed["status"] == "server_error" and failed["answer"]
    assert qa.answer_question("   ", outputs, cards, quality, eda)["reason"] == "empty"
    assert qa.answer_question("Air?", outputs, cards, quality, eda)["source"] == "fallback"      # no client given


# ============================================================================= optional Hopsworks read
def test_hopsworks_read_without_credentials_reports_a_clean_failure(monkeypatch):
    monkeypatch.delenv("HOPSWORKS_API_KEY", raising=False)
    result = D.fetch_hopsworks(timeout_s=5)
    assert result["ok"] is False and "not configured" in result["error"] and result["features"] is None


def test_a_frozen_hopsworks_instance_cannot_hang_the_dashboard(monkeypatch):
    import src.utils.storage as storage_module

    class Frozen:
        def __init__(self, *args, **kwargs):
            time.sleep(3)

    monkeypatch.setattr(storage_module, "Storage", Frozen)
    started = time.perf_counter()
    result = D.fetch_hopsworks(timeout_s=0.3)
    assert result["ok"] is False and "timeout" in result["error"] and time.perf_counter() - started < 2


# ============================================================================= the Streamlit app
APP = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src" / "dashboard" / "app.py")


@pytest.fixture
def app_test(monkeypatch):
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    def build(paths):
        monkeypatch.setattr(D, "Paths", lambda: paths)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        return AppTest.from_file(APP, default_timeout=120)

    return build


def test_app_renders_every_empty_state_when_the_repo_has_no_artifacts(app_test, tmp_path):
    at = app_test(D.Paths(data=tmp_path / "d", report=tmp_path / "r", models=tmp_path / "m")).run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info)
    assert "No forecast has been published yet" in text and "has not written a report yet" in text


def test_app_renders_a_populated_repo_and_the_simulator_and_chat_work(app_test, repo):
    before = {p.name: sha(p) for p in (repo.outputs, repo.history, repo.db, repo.features)}
    at = app_test(repo).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.slider) == 8 and any(b.label == "Run Alert Agent (dry run)" for b in at.button)
    button = lambda label: next(b for b in at.button if b.label == label)           # noqa: E731
    button("Smog episode").click().run()
    assert [s.value for s in at.slider][0] == 320.0
    button("Run Alert Agent (dry run)").click().run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "Template fallback" in html and "Production logs untouched" in html      # no GROQ key in the test
    button("Will I need an umbrella?").click().run()
    assert not at.exception and [m.name for m in at.chat_message] == ["user", "assistant"]
    assert {p.name: sha(p) for p in (repo.outputs, repo.history, repo.db, repo.features)} == before
