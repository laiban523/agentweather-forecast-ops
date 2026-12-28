"""Phase 3 tests: hazard rules, Groq failure handling and fallback, LLM-as-a-Judge auditor,
dry-run isolation, drift detection and the LangGraph workflow.

Everything runs offline: Groq is replaced by scripted transports, so no key or network is needed.
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import config
from src.agents import drift, judge, rules, writers
from src.agents.graph import build_graph, read_outputs, run_pipeline
from src.agents.llm import GroqClient
from src.ingestion import processing as proc
from src.training import common, train
from src.training.models import FAMILY_CLASSICAL
from src.utils.storage import AGENT_CALL_LOG, DRIFT_LOG, FORECAST_LEDGER, Storage
from tests.test_training import synthetic_raw

CALM = {"aqi": 60, "temperature_c": 22.0, "precipitation_mm": 0.0, "rain_probability_pct": 10,
        "humidity_pct": 50, "uv_index": 3.0, "wind_speed": 3.0, "wind_direction": 200}
NOW = pd.Timestamp("2026-06-10 12:00", tz="UTC")


def hazard_ids(forecast):
    return {h.hazard_id: h.severity for h in rules.evaluate_forecast({**CALM, **forecast})}


# ----------------------------------------------------------------------------- scripted Groq
class Script:
    """Transport that replays a list of replies; an Exception instance is raised."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, model, messages, max_tokens, temperature, timeout, json_mode):
        self.calls.append((model, json_mode))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, BaseException):
            raise reply
        return reply(model, messages) if callable(reply) else reply


class FakeTimeout(Exception):
    pass


FakeTimeout.__name__ = "APITimeoutError"


class FakeRateLimit(Exception):
    status_code = 429


class FakeServerError(Exception):
    status_code = 503


def client_for(*replies):
    script = Script(*replies)
    return GroqClient(api_key="test", transport=script, sleep=lambda s: None), script


def good_alert(forecast=None, extra=""):
    return json.dumps({
        "public": f"Air quality is forecast at 145 AQI, above the 101 threshold. Limit time outdoors. {extra}",
        "sensitive_groups": "Air quality is poor at 145 AQI. Stay indoors and keep medication close.",
        "outdoor_workers": "Air quality of 145 AQI calls for an N95 mask and regular breaks.",
    })


AQI_FORECAST = {**CALM, "aqi": 145}


def judge_ok(model, messages):
    return json.dumps({"score": 90, "issues": []})


def routed(alert_text, judge_reply=judge_ok):
    """Reply by model: the 70b drafts, the 8b judges."""
    def reply(model, messages):
        return judge_reply(model, messages) if model.endswith("oss-20b") else alert_text
    return reply


# ============================================================================= rules
@pytest.mark.parametrize("forecast,expected", [
    ({"aqi": 100}, {}), ({"aqi": 101}, {"air_quality": "advisory"}),
    ({"aqi": 160}, {"air_quality": "warning"}), ({"aqi": 250}, {"air_quality": "severe"}),
    ({"temperature_c": 40, "humidity_pct": 20}, {"heat": "warning", "low_humidity": "advisory"}),
    ({"temperature_c": 4}, {"cold": "advisory"}), ({"temperature_c": 0}, {"cold": "warning"}),
    ({"temperature_c": -6}, {"cold": "severe"}),
    ({"precipitation_mm": 3}, {"heavy_rain": "advisory"}), ({"precipitation_mm": 10}, {"heavy_rain": "warning"}),
    ({"precipitation_mm": 30}, {"heavy_rain": "severe"}),
    ({"rain_probability_pct": 70}, {"rain_likely": "advisory"}), ({"rain_probability_pct": 69}, {}),
    ({"humidity_pct": 92}, {"high_humidity": "advisory"}), ({"humidity_pct": 96}, {"high_humidity": "warning"}),
    ({"humidity_pct": 20}, {"low_humidity": "advisory"}), ({"humidity_pct": 10}, {"low_humidity": "warning"}),
    ({"uv_index": 6}, {"uv": "advisory"}), ({"uv_index": 9}, {"uv": "warning"}), ({"uv_index": 12}, {"uv": "severe"}),
    ({"wind_speed": 11}, {"wind": "advisory"}), ({"wind_speed": 18}, {"wind": "warning"}),
    ({"wind_speed": 25}, {"wind": "severe"}),
])
def test_hazard_rules_for_every_metric_group(forecast, expected):
    assert hazard_ids(forecast) == expected


def test_calm_forecast_has_no_hazards():
    assert rules.evaluate_forecast(CALM) == []


def test_heat_uses_the_heat_index_so_humidity_raises_the_level():
    assert hazard_ids({"temperature_c": 30, "humidity_pct": 40}).get("heat") is None
    assert hazard_ids({"temperature_c": 30, "humidity_pct": 85})["heat"] == "advisory"   # feels hotter than 32
    assert rules.SEVERITY_RANK[hazard_ids({"temperature_c": 36, "humidity_pct": 65})["heat"]] > \
        rules.SEVERITY_RANK[hazard_ids({"temperature_c": 36, "humidity_pct": 25})["heat"]]
    assert rules.heat_index_c(20, 90) == 20       # cool air: heat index is just the air temperature


def test_wind_direction_alone_never_triggers_and_nan_is_skipped():
    assert hazard_ids({"wind_direction": 359}) == {}
    forecast = {**CALM, "aqi": float("nan"), "uv_index": None, "wind_speed": 30}
    assert {h.hazard_id for h in rules.evaluate_forecast(forecast)} == {"wind"}


def test_hazards_sorted_most_severe_first_and_signature_changes_with_severity():
    hazards = rules.evaluate_forecast({**CALM, "aqi": 160, "uv_index": 7})
    assert [h.hazard_id for h in hazards] == ["air_quality", "uv"]
    worse = rules.evaluate_forecast({**CALM, "aqi": 210, "uv_index": 7})
    assert rules.hazard_signature(hazards) != rules.hazard_signature(worse)
    assert rules.top_severity(worse) == "severe"


def test_templates_cover_all_audiences_and_pass_the_auditor():
    forecast = {**CALM, "aqi": 160, "temperature_c": 36, "humidity_pct": 70, "uv_index": 9}
    hazards = rules.evaluate_forecast(forecast)
    alert = rules.template_alert(forecast, hazards, NOW)
    assert set(alert) == set(rules.AUDIENCES) and all(alert.values())
    result = judge.audit_alert(alert, forecast, hazards)
    assert result.passed and result.ungrounded_numbers == [] and result.missing_hazards == {}
    report = rules.template_report(forecast, hazards, NOW)
    assert judge.audit_report(report, forecast, hazards)["passed"]
    assert rules.template_alert(CALM, [], NOW) == {}


# ============================================================================= LLM client
def test_groq_failures_are_retried_logged_and_never_raise():
    client, script = client_for(FakeTimeout("timed out"), FakeRateLimit("slow down"), "hello")
    result = client.chat("alert_agent", "m", "s", "u")
    assert result.ok and result.text == "hello" and result.attempts == 3
    assert [c["status"] for c in client.calls] == ["timeout", "rate_limited", "success"]
    assert all(c["latency_ms"] >= 0 and c["prompt"] and c["agent"] == "alert_agent" for c in client.calls)


def test_groq_gives_up_after_bounded_retries_and_records_every_attempt():
    client, script = client_for(FakeServerError("503"))
    result = client.chat("alert_agent", "m", "s", "u")
    assert not result.ok and result.status == "server_error" and len(script.calls) == 3
    assert len(client.calls) == 3 and all(c["status"] == "server_error" for c in client.calls)


def test_empty_reply_and_missing_key_and_disabled_are_logged_without_exceptions():
    client, _ = client_for("")
    assert client.chat("a", "m", "s", "u").status == "empty_response"
    nokey = GroqClient(api_key="", transport=None)
    nokey.api_key = None
    nokey.transport = None
    assert nokey.chat("a", "m", "s", "u").status == "no_api_key"
    off = GroqClient(enabled=False)
    assert off.chat("a", "m", "s", "u").status == "disabled"
    assert off.calls[0]["error"]


def test_non_retryable_api_error_is_not_retried():
    err = Exception("bad request")
    err.status_code = 400
    client, script = client_for(err)
    assert client.chat("a", "m", "s", "u").status == "api_error" and len(script.calls) == 1


# ============================================================================= alert writing + judge
def test_groq_failure_falls_back_to_template_and_logs_the_failure():
    client, _ = client_for(FakeServerError("503"))
    outcome = writers.produce_alert(client, AQI_FORECAST, rules.evaluate_forecast(AQI_FORECAST), NOW)
    assert outcome.source == "template" and set(outcome.texts) == set(rules.AUDIENCES)
    assert "server_error" in outcome.reason
    failed = [c for c in client.calls if c["status"] != "success"]
    assert failed and all(c["error"] for c in failed)


def test_grounded_groq_alert_is_published_with_a_quality_score():
    client, _ = client_for(routed(good_alert()))
    hazards = rules.evaluate_forecast(AQI_FORECAST)
    outcome = writers.produce_alert(client, AQI_FORECAST, hazards, NOW)
    assert outcome.source == "llm" and outcome.audit["passed"]
    assert outcome.quality_score >= judge.PASS_SCORE
    draft = next(c for c in client.calls if c["agent"] == "alert_agent")
    assert draft["alert_quality_score"] == pytest.approx(outcome.quality_score)
    assert any(c["agent"] == "alert_judge" for c in client.calls)


def test_judge_catches_a_hallucinated_number_and_the_template_is_published():
    bad = json.dumps({
        "public": "Air quality will hit 312 AQI tonight. Stay indoors.",
        "sensitive_groups": "AQI of 145 is unhealthy. Stay inside.",
        "outdoor_workers": "AQI of 145 means you should wear an N95 mask.",
    })
    client, _ = client_for(routed(bad))
    hazards = rules.evaluate_forecast(AQI_FORECAST)
    outcome = writers.produce_alert(client, AQI_FORECAST, hazards, NOW)
    assert outcome.source == "template" and not outcome.audit["passed"]
    assert {"audience": "public", "number": "312"} in outcome.audit["ungrounded_numbers"]
    assert outcome.quality_score < judge.PASS_SCORE
    assert "312" not in " ".join(outcome.texts.values())
    draft = next(c for c in client.calls if c["agent"] == "alert_agent")
    assert draft["alert_quality_score"] < judge.PASS_SCORE


def test_judge_flags_missing_audience_and_missing_hazard():
    hazards = rules.evaluate_forecast({**AQI_FORECAST, "uv_index": 9})
    alert = {"public": "Air quality is 145 AQI. Limit outdoor time.", "sensitive_groups": "", "outdoor_workers": "145 AQI"}
    result = judge.audit_alert(alert, {**AQI_FORECAST, "uv_index": 9}, hazards)
    assert not result.passed
    assert result.missing_audiences == ["sensitive_groups"]
    assert "uv" in result.missing_hazards["public"]


def test_judge_ignores_clock_times_dates_and_mask_codes_but_checks_rounding():
    alert = {a: f"At 19:00 PKT on 2026-06-11 wear an N95 mask: air quality is 145 AQI." for a in rules.AUDIENCES}
    hazards = rules.evaluate_forecast(AQI_FORECAST)
    assert judge.audit_alert(alert, AQI_FORECAST, hazards).ungrounded_numbers == []
    precise = {**AQI_FORECAST, "temperature_c": 36.46}
    assert judge.is_grounded("36.5", 36.5, [36.46]) and not judge.is_grounded("36.6", 36.6, [36.46])


def test_unavailable_llm_judge_still_audits_deterministically_and_is_flagged():
    def judge_down(model, messages):
        raise FakeServerError("judge down")
    client, _ = client_for(routed(good_alert(), judge_down))
    hazards = rules.evaluate_forecast(AQI_FORECAST)
    outcome = writers.produce_alert(client, AQI_FORECAST, hazards, NOW)
    assert outcome.source == "llm" and outcome.audit["llm_judge"] == "unavailable"
    assert outcome.quality_score >= judge.PASS_SCORE            # clean text, deterministic score only


def test_malformed_json_from_groq_uses_the_template():
    client, _ = client_for("Sure! Here is an alert, no JSON.")
    outcome = writers.produce_alert(client, AQI_FORECAST, rules.evaluate_forecast(AQI_FORECAST), NOW)
    assert outcome.source == "template" and "not valid alert JSON" in outcome.reason


def test_report_with_invented_numbers_falls_back_to_template():
    client, _ = client_for("Headline: it will be 51.3 degrees in Islamabad.")
    report = writers.produce_report(client, CALM, [], NOW, NOW)
    assert report.source == "template" and "51.3" not in report.text
    ok, _ = client_for("Calm day ahead. Temperature near 22.0 °C with 50% humidity.")
    assert writers.produce_report(ok, CALM, [], NOW, NOW).source == "llm"


# ============================================================================= drift
def test_psi_and_ks_detect_a_shift_but_not_noise():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 2000)
    assert drift.psi(ref, rng.normal(0, 1, 500)) < 0.1
    assert drift.psi(ref, rng.normal(2.5, 1, 500)) > drift.PSI_SEVERE
    stat, p = drift.ks_test(ref, rng.normal(2.5, 1, 500))
    assert stat > drift.KS_STAT_THRESHOLD and p < drift.KS_P_THRESHOLD
    assert np.isnan(drift.psi(np.array([1.0]), np.array([1.0, 2.0])))


def drift_features(shift=0.0, metrics=None, hours=24 * 50, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range(end=NOW, periods=hours, freq="h", tz="UTC")
    df = pd.DataFrame({"timestamp": index, "has_target": True})
    for metric, cols in drift.DATA_COLUMNS.items():
        for col in cols:
            df[col] = rng.normal(10, 2, hours)
    live = df["timestamp"] > NOW - pd.Timedelta(hours=drift.CURRENT_HOURS)
    for metric in metrics or []:
        for col in drift.DATA_COLUMNS[metric]:
            df.loc[live, col] += shift
    return df


EMPTY_LOG = pd.DataFrame(columns=["event_id", "timestamp", "metric", "drift_type", "score", "threshold", "action_taken"])
EMPTY_LEDGER = pd.DataFrame(columns=["forecast_time", "target_time", "metric", "forecast", "model_name", "model_version"])


def test_no_drift_on_stable_data_and_baseline_rows_are_logged_once_per_day():
    report = drift.detect_drift(drift_features(), EMPTY_LEDGER, {}, EMPTY_LOG, now=NOW)
    assert report.drifted_data_metrics == [] and not report.retrain_triggered
    assert report.events and all(e["action_taken"] == "none" for e in report.events)
    logged = pd.DataFrame(report.events)
    again = drift.detect_drift(drift_features(), EMPTY_LEDGER, {}, logged, now=NOW + pd.Timedelta(hours=1))
    assert again.events == []


def test_severe_data_drift_in_many_metrics_triggers_retraining_with_cooldown():
    shifted = list(drift.DATA_COLUMNS)[:6]
    features = drift_features(shift=8.0, metrics=shifted)
    report = drift.detect_drift(features, EMPTY_LEDGER, {}, EMPTY_LOG, now=NOW)
    assert set(shifted) <= set(report.drifted_data_metrics)
    assert report.retrain_triggered and "severe data drift" in report.retrain_reason
    logged = pd.DataFrame(report.events)
    assert (logged["action_taken"] == "retrain_triggered").any() and (logged["drift_type"] == "data_psi").any()
    again = drift.detect_drift(features, EMPTY_LEDGER, {}, logged, now=NOW + pd.Timedelta(hours=2))
    assert not again.retrain_triggered and "already requested" in again.retrain_reason


def test_moderate_data_drift_is_logged_but_does_not_retrain():
    features = drift_features(shift=3.0, metrics=["aqi", "temperature_c"])
    report = drift.detect_drift(features, EMPTY_LEDGER, {}, EMPTY_LOG, now=NOW)
    assert "aqi" in report.drifted_data_metrics and not report.retrain_triggered
    assert any(e["action_taken"] == "drift_noted" for e in report.events)


def ledger_with_error(metric, error, n=48, val_rmse=1.0):
    times = pd.date_range(end=NOW, periods=n, freq="h", tz="UTC")
    features = pd.DataFrame({"timestamp": times, metric: 10.0})
    ledger = pd.DataFrame({"forecast_time": times - pd.Timedelta(hours=24), "target_time": times, "metric": metric,
                           "forecast": 10.0 + error, "model_name": "m", "model_version": "1"})
    return features, ledger


def test_model_drift_fires_when_rolling_error_exceeds_1_5x_validation_rmse():
    features, ledger = ledger_with_error("temperature_c", error=2.0)
    report = drift.detect_drift(features.assign(has_target=True), ledger, {"temperature_c": {"val_rmse": 1.0}},
                                EMPTY_LOG, now=NOW)
    assert report.drifted_model_metrics == ["temperature_c"] and report.retrain_triggered
    assert report.model_drift["temperature_c"]["rolling_rmse"] == pytest.approx(2.0)
    healthy_f, healthy_l = ledger_with_error("temperature_c", error=1.2)
    ok = drift.detect_drift(healthy_f.assign(has_target=True), healthy_l, {"temperature_c": {"val_rmse": 1.0}},
                            EMPTY_LOG, now=NOW)
    assert ok.drifted_model_metrics == [] and not ok.retrain_triggered


def test_model_drift_needs_enough_matured_forecasts_and_a_champion():
    features, ledger = ledger_with_error("temperature_c", error=5.0, n=10)
    report = drift.detect_drift(features.assign(has_target=True), ledger, {"temperature_c": {"val_rmse": 1.0}},
                                EMPTY_LOG, now=NOW)
    assert report.drifted_model_metrics == [] and "matured" in report.skipped["model_drift:temperature_c"]
    none = drift.detect_drift(features.assign(has_target=True), ledger, {}, EMPTY_LOG, now=NOW)
    assert "no champion" in none.skipped["model_drift:temperature_c"]


def test_wind_direction_model_error_is_circular():
    features, ledger = ledger_with_error("wind_direction", error=0.0)
    features["wind_direction"], ledger["forecast"] = 359.0, 1.0       # 2 degrees apart across north
    errors = drift.rolling_errors(ledger, features, NOW, "wind_direction")
    assert np.abs(errors).max() == pytest.approx(2.0)


def test_drift_is_skipped_with_too_little_history():
    report = drift.detect_drift(drift_features(hours=60), EMPTY_LEDGER, {}, EMPTY_LOG, now=NOW)
    assert "not enough data" in report.skipped["data_drift"] and report.events == []


# ============================================================================= storage schema
def test_agent_call_log_gains_alert_quality_score_on_an_existing_database(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    con = sqlite3.connect(data / "agentweather.db")
    con.execute("CREATE TABLE agent_call_log (call_id TEXT, timestamp TEXT, agent TEXT, model TEXT, prompt TEXT, "
                "response TEXT, latency_ms REAL, status TEXT, error TEXT, PRIMARY KEY (call_id))")
    con.execute("INSERT INTO agent_call_log VALUES ('old', '2026-01-01T00:00:00Z', 'a', 'm', 'p', 'r', 1.0, 'success', '')")
    con.commit(); con.close()
    storage = Storage(data_dir=data, models_dir=tmp_path / "models", force_local=True)
    storage.append_log(AGENT_CALL_LOG, pd.DataFrame([{"call_id": "new", "timestamp": NOW, "agent": "alert_agent",
                                                      "alert_quality_score": 91.5}]))
    log = storage.read_log(AGENT_CALL_LOG)
    assert set(log["call_id"]) == {"old", "new"}
    assert log.set_index("call_id").loc["new", "alert_quality_score"] == 91.5


# ============================================================================= workflow
@pytest.fixture(scope="module")
def features_frame():
    built, _, _ = proc.run_pipeline(synthetic_raw(hours=24 * 40, seed=3))
    return built.sort_values("timestamp").reset_index(drop=True)


@pytest.fixture
def storage(tmp_path, features_frame):
    store = Storage(data_dir=tmp_path / "data", models_dir=tmp_path / "models", force_local=True)
    store.write_features(features_frame)
    return store


def table_counts(storage):
    con = sqlite3.connect(storage.db_path)
    try:
        return {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in (FORECAST_LEDGER, AGENT_CALL_LOG, DRIFT_LOG)}
    finally:
        con.close()


def test_graph_has_the_four_agents_in_order(storage):
    from src.agents.graph import AgentContext
    graph = build_graph(AgentContext(storage=storage, client=client_for("x")[0])).get_graph()
    nodes = [n for n in graph.nodes if not n.startswith("__")]
    assert nodes == ["forecast_agent", "alert_agent", "drift_agent", "weather_report_agent"]


def test_dry_run_writes_nothing_even_though_it_calls_groq(storage):
    client, script = client_for(routed(good_alert()), "Calm report. Temperature near 22.0 °C.")
    state = run_pipeline(storage, client, mode="daily", dry_run=True, now=NOW,
                         forecast_override=AQI_FORECAST)
    assert state["hazards"] and state["alert_source"] == "llm" and state["report"]
    assert script.calls, "dry run must still exercise the LLM path"
    assert table_counts(storage) == {FORECAST_LEDGER: 0, AGENT_CALL_LOG: 0, DRIFT_LOG: 0}
    assert not (storage.data_dir / "agent_outputs.json").exists()
    assert not (storage.data_dir / "agent_history.jsonl").exists()
    assert state["persisted"] == {"ledger": 0, "agent_call_log": 0, "drift_log": 0, "outputs": False}


def test_dry_run_on_real_storage_path_does_not_touch_the_ledger(storage):
    state = run_pipeline(storage, client_for(FakeServerError("down"))[0], mode="hourly", dry_run=True, now=None)
    assert state["forecast"] and state["ledger_rows"]          # computed ...
    assert table_counts(storage)[FORECAST_LEDGER] == 0         # ... but never written


def test_forecast_agent_uses_naive_persistence_without_a_champion_and_writes_the_ledger(storage):
    client, _ = client_for(FakeServerError("down"))
    state = run_pipeline(storage, client, mode="hourly", now=None)
    assert set(state["forecast"]) == set(config.RAW_METRICS)
    assert {i["model"] for i in state["model_info"].values()} == {"naive_persistence"}
    ledger = storage.read_log(FORECAST_LEDGER)
    assert len(ledger) == 8 and set(ledger["metric"]) == set(config.RAW_METRICS)
    assert (ledger["target_time"] - ledger["forecast_time"] == pd.Timedelta(hours=24)).all()


def test_forecast_agent_loads_the_champion_from_the_registry(storage, features_frame):
    frame = common.add_circular_targets(features_frame.sort_values("timestamp").reset_index(drop=True))
    train.run_training(frame=frame, metrics=["temperature_c"], families=[FAMILY_CLASSICAL], val_days=5,
                       report_dir=storage.data_dir / "report", register=True, storage=storage)
    state = run_pipeline(storage, client_for(FakeServerError("down"))[0], mode="hourly", dry_run=True)
    assert state["model_info"]["temperature_c"]["model"] == FAMILY_CLASSICAL
    assert state["model_info"]["aqi"]["model"] == "naive_persistence"
    live_temp = state["forecast"]["temperature_c"]
    assert config.VALID_RANGES["temperature_c"][0] <= live_temp <= config.VALID_RANGES["temperature_c"][1]


def test_new_alert_triggers_report_and_everything_is_logged(storage):
    client, _ = client_for(routed(good_alert()), "Poor air today. The US AQI is forecast at 145.")
    state = run_pipeline(storage, client, mode="hourly", now=NOW, forecast_override=AQI_FORECAST,
                         outputs_path=storage.data_dir / "agent_outputs.json")
    # override skips model forecasting, so only the call log and outputs are written
    assert state["is_new_alert"] and state["report_source"] == "llm"
    calls = storage.read_log(AGENT_CALL_LOG)
    assert {"alert_agent", "alert_judge", "report_agent"} <= set(calls["agent"])
    scored = calls[calls["agent"] == "alert_agent"]["alert_quality_score"].dropna()
    assert len(scored) == 1 and scored.iloc[0] >= judge.PASS_SCORE
    out = read_outputs(storage.data_dir / "agent_outputs.json")
    assert out["alert"]["source"] == "llm" and out["report"]["trigger"] == "new_alert"
    history = (storage.data_dir / "agent_history.jsonl").read_text().strip().splitlines()
    assert {json.loads(line)["type"] for line in history} == {"alert", "report"}


def test_same_alert_next_hour_is_not_new_and_does_not_rewrite_the_report(storage):
    path = storage.data_dir / "agent_outputs.json"
    first, _ = client_for(routed(good_alert()), "Report one. AQI 145.")
    run_pipeline(storage, first, mode="hourly", now=NOW, forecast_override=AQI_FORECAST, outputs_path=path)
    second, script = client_for(FakeServerError("must not be called"))
    state = run_pipeline(storage, second, mode="hourly", now=NOW + pd.Timedelta(hours=1),
                         forecast_override=AQI_FORECAST, outputs_path=path)
    assert not state["is_new_alert"] and state["report"] == "" and not script.calls
    assert read_outputs(path)["report"]["text"] == "Report one. AQI 145."
    worse = {**AQI_FORECAST, "aqi": 210}
    third, _ = client_for("not json")
    escalated = run_pipeline(storage, third, mode="hourly", now=NOW + pd.Timedelta(hours=2),
                             forecast_override=worse, outputs_path=path)
    assert escalated["is_new_alert"] and escalated["alert_source"] == "template"


def test_daily_mode_always_writes_the_report_and_clear_weather_clears_the_alert(storage):
    path = storage.data_dir / "agent_outputs.json"
    run_pipeline(storage, client_for(FakeServerError("x"))[0], mode="hourly", now=NOW,
                 forecast_override=AQI_FORECAST, outputs_path=path)
    assert read_outputs(path)["alert"]["texts"]
    state = run_pipeline(storage, client_for("Calm day. Temperature near 22.0 °C.")[0], mode="daily",
                         now=NOW + pd.Timedelta(hours=3), forecast_override=CALM, outputs_path=path)
    assert state["report"] and not state["hazards"]
    out = read_outputs(path)
    assert out["alert"]["texts"] == {} and out["report"]["trigger"] == "daily"


def test_a_crashing_agent_is_recorded_and_the_other_agents_still_run(storage, monkeypatch):
    from src.agents import graph as graph_mod

    def boom(*a, **k):
        raise RuntimeError("drift exploded")
    monkeypatch.setattr(graph_mod.drift_mod, "detect_drift", boom)
    state = run_pipeline(storage, client_for(FakeServerError("down"))[0], mode="hourly", now=None)
    assert any("drift_agent" in e for e in state["errors"])
    assert state["forecast"] and state["retrain_triggered"] is False
    assert table_counts(storage)[FORECAST_LEDGER] == 8


def test_missing_features_do_not_crash_the_run(tmp_path):
    empty = Storage(data_dir=tmp_path / "d", models_dir=tmp_path / "m", force_local=True)
    state = run_pipeline(empty, client_for("x")[0], mode="hourly")
    assert state["forecast"] == {} and any("forecast_agent" in e for e in state["errors"])
