"""AgentWeather live dashboard (Streamlit).

    streamlit run src/dashboard/app.py

Reads the artifacts that the GitHub Actions workflows commit (``data/`` and ``report/``), so the
deployed app updates itself whenever a workflow pushes. Six sections:

1. Forecast        24-hour forecast cards and charts for all eight columns, data quality, champions
2. Broadcast       the news-style report and the current advisory for three audiences
3. What-if         sliders that run the real LangGraph workflow in dry-run mode (nothing is logged)
4. Agent activity  alerts, LLM-as-a-Judge scores, drift events, Groq call log and failures
5. EDA / models    EDA figures, champion-challenger benchmarks, SHAP and LIME
6. Ask             a Groq chatbot grounded in the latest artifacts, with a rule-based fallback
"""
from __future__ import annotations

import html
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                      # Streamlit only adds this file's folder to sys.path
    sys.path.insert(0, str(ROOT))

import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
import plotly.graph_objects as go                   # noqa: E402
import streamlit as st                              # noqa: E402
from plotly.subplots import make_subplots           # noqa: E402

from src import config                              # noqa: E402
from src.agents import rules                        # noqa: E402
from src.agents.drift import MODEL_DRIFT_RATIO, MIN_MATURED_FORECASTS, PSI_SEVERE, PSI_THRESHOLD  # noqa: E402
from src.agents.llm import GroqClient               # noqa: E402
from src.dashboard import data as D                 # noqa: E402
from src.dashboard import qa, simulator             # noqa: E402

REPO_URL = "https://github.com/laiban523/agentweather-forecast-ops"
PKT = pd.Timedelta(hours=5)
MAX_QA_QUESTIONS = 15                               # per browser session: protects the free Groq quota
MAX_SIM_LLM_RUNS = 20

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#338ced", "#e76624", "#00a888", "#d28e05",
                                                      "#e24d8b", "#0aac23", "#9887ef")
INK, MUTED, GRID, SURFACE = "#e8ecf4", "#9aa6bd", "rgba(154,166,189,0.16)", "#131b30"
SEVERITY_NAME = {"advisory": "ADVISORY", "warning": "WARNING", "severe": "SEVERE"}

st.set_page_config(page_title="AgentWeather · Islamabad", page_icon="⛅", layout="wide",
                   initial_sidebar_state="expanded")

CSS = f"""
<style>
.block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
.aw-hero {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; justify-content:space-between;
  background: linear-gradient(120deg, #16264a 0%, #0f1a33 60%, #101a30 100%); border:1px solid #243153;
  border-radius:16px; padding:18px 22px; margin-bottom:14px; color:{INK}; }}
.aw-hero > div:first-child {{ flex:1 1 460px; min-width:0; }}
.aw-hero h1 {{ margin:0; font-size:1.7rem; letter-spacing:.2px; }}
.aw-hero .sub {{ color:{MUTED}; font-size:.92rem; margin-top:2px; }}
.pill {{ display:inline-block; padding:3px 10px; border-radius:999px; font-size:.74rem; font-weight:700;
  letter-spacing:.5px; border:1px solid transparent; margin-right:6px; }}
.pill.live {{ background:rgba(10,172,35,.16); color:#4ade80; border-color:rgba(10,172,35,.45); }}
.pill.delayed {{ background:rgba(210,142,5,.16); color:#fbbf24; border-color:rgba(210,142,5,.45); }}
.pill.stale {{ background:rgba(229,72,77,.16); color:#fb7185; border-color:rgba(229,72,77,.45); }}
.pill.info {{ background:rgba(51,140,237,.14); color:#7cb8f7; border-color:rgba(51,140,237,.4); }}
.pill.llm {{ background:rgba(0,168,136,.15); color:#2dd4bf; border-color:rgba(0,168,136,.4); }}
.pill.tmpl {{ background:rgba(210,142,5,.15); color:#fbbf24; border-color:rgba(210,142,5,.4); }}
.hazard-banner {{ border-radius:12px; padding:12px 16px; margin:6px 0 14px; border-left:6px solid; font-size:.98rem; color:{INK}; }}
.hazard-banner.clear {{ background:rgba(10,172,35,.10); border-color:#0aac23; }}
.card {{ background:{SURFACE}; border:1px solid #232f4d; border-radius:14px; padding:14px 16px; min-height:176px;
  position:relative; overflow:hidden; color:{INK}; }}
.card .chips {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:4px; min-height:22px; }}
.card::before {{ content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:#2a3a63; }}
.card.sev-advisory::before {{ background:#d28e05; }} .card.sev-warning::before {{ background:#e76624; }}
.card.sev-severe::before {{ background:#e5484d; }}
.card .label {{ color:{MUTED}; font-size:.78rem; text-transform:uppercase; letter-spacing:.8px; }}
.card .value {{ font-size:2.0rem; font-weight:700; line-height:1.15; margin:4px 0 2px; }}
.card .unit {{ font-size:.95rem; color:{MUTED}; font-weight:500; margin-left:4px; }}
.card .delta {{ font-size:.85rem; color:{MUTED}; }}
.card .foot {{ font-size:.72rem; color:#6f7c97; margin-top:8px; }}
.card .chip {{ display:inline-block; font-size:.7rem; font-weight:700; padding:2px 8px; border-radius:6px; color:#0b1020; }}
.tile {{ background:{SURFACE}; border:1px solid #232f4d; border-radius:12px; padding:12px 14px; min-height:104px; color:{INK}; }}
.tile .t {{ color:{MUTED}; font-size:.74rem; text-transform:uppercase; letter-spacing:.7px; }}
.tile .v {{ font-size:1.5rem; font-weight:700; margin-top:2px; }}
.tile .s {{ color:#6f7c97; font-size:.76rem; margin-top:2px; }}
.tile .unit {{ font-size:.85rem; color:{MUTED}; font-weight:500; margin-left:4px; }}
.news {{ background:linear-gradient(135deg,#141e38,#0f1830); border:1px solid #27355a; border-radius:16px; padding:22px 26px; color:{INK}; }}
.news .ribbon {{ display:inline-block; background:#e5484d; color:white; font-weight:800; font-size:.72rem; letter-spacing:1.4px;
  padding:3px 10px; border-radius:4px; margin-right:10px; }}
.news .meta {{ color:{MUTED}; font-size:.82rem; }}
.news h2 {{ margin:.5rem 0 .6rem; font-size:1.55rem; line-height:1.25; }}
.news p {{ font-size:1.02rem; line-height:1.6; color:#d5dcec; margin:0 0 .7rem; }}
.advice {{ background:{SURFACE}; border:1px solid #232f4d; border-radius:12px; padding:12px 14px; min-height:96px; color:{INK}; }}
.advice .who {{ color:{MUTED}; font-size:.74rem; text-transform:uppercase; letter-spacing:.7px; margin-bottom:6px; }}
.advice p {{ margin:0; font-size:.93rem; line-height:1.5; }}
.small-note {{ color:#6f7c97; font-size:.8rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap:4px; }}
.stTabs [data-baseweb="tab"] {{ padding:8px 14px; border-radius:10px 10px 0 0; }}
</style>
"""


# --------------------------------------------------------------------------- setup
def _load_secrets() -> None:
    """Streamlit Cloud secrets -> environment (never printed)."""
    try:
        for key in ("GROQ_API_KEY", "HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT_NAME", "HOPSWORKS_HOST"):
            if not os.getenv(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:                                  # noqa: BLE001 - no secrets file locally
        pass


def _signature(paths: D.Paths) -> tuple:
    out = []
    for path in (paths.outputs, paths.history, paths.db, paths.features, paths.report / "model_benchmarks.csv"):
        try:
            out.append(Path(path).stat().st_mtime_ns)
        except OSError:
            out.append(0)
    return tuple(out)


@st.cache_data(ttl=600, show_spinner=False)
def load_bundle(signature: tuple) -> dict:
    """Every table and summary the page needs. ``signature`` (file mtimes) busts the cache on new commits."""
    paths = D.Paths()
    outputs = D.load_outputs(paths)
    features = D.load_features(paths)
    ledger = D.load_table("forecast_ledger", paths)
    calls = D.load_table("agent_call_log", paths)
    drift_log = D.load_table("drift_log", paths)
    history = D.load_history(paths)
    eda = D.load_eda_summary(paths)
    matured = D.matured_forecasts(ledger, D.load_features(paths, hours=None))
    return {"outputs": outputs, "features": features, "ledger": ledger, "calls": calls, "drift_log": drift_log,
            "history": history, "eda": eda, "explain": D.load_explainability(paths),
            "benchmarks": D.load_benchmarks(paths), "versions": D.model_versions(paths),
            "matured": matured, "skill": D.live_skill(matured), "quality": D.data_quality_summary(features, eda),
            "llm": D.llm_summary(calls), "drift": D.drift_summary(drift_log), "ops": D.ops_summary(paths),
            "alerts": D.alerts_frame(history), "reports": D.reports_frame(history)}


@st.cache_data(ttl=900, show_spinner=False)
def load_hopsworks() -> dict:
    return D.fetch_hopsworks(timeout_s=25.0)


def esc(text) -> str:
    return html.escape(str(text or ""))


def local(ts):
    """UTC timestamp(s) -> naive Islamabad time for plotting."""
    ts = pd.to_datetime(ts, utc=True)
    return (ts + PKT).tz_localize(None) if isinstance(ts, pd.Timestamp) else (ts + PKT).dt.tz_localize(None)


def pill(text: str, kind: str = "info") -> str:
    return f'<span class="pill {kind}">{esc(text)}</span>'


def tile(title: str, value: str, sub: str = "") -> str:
    return f'<div class="tile"><div class="t">{esc(title)}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=8, r=8, t=34, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=12), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, showline=False)
    return fig


# --------------------------------------------------------------------------- header
def render_header(b: dict, hops: dict | None) -> None:
    outputs, features = b["outputs"], b["features"]
    fresh = D.freshness(features)
    status = fresh["status"]
    kind = {"live": "live", "delayed": "delayed"}.get(status, "stale")
    issue = pd.to_datetime(outputs.get("issue_time"), utc=True, errors="coerce")
    target = pd.to_datetime(outputs.get("target_time"), utc=True, errors="coerce")
    quality = b["quality"]["latest"]
    source = "Hopsworks live" if hops and hops.get("ok") else "committed repo data"
    badges = pill(f"● {status.upper()}", kind) + pill(f"Data: {source}", "info")
    if quality is not None:
        badges += pill(f"Data quality {quality:.0f}/100", "live" if quality >= 90 else "delayed")
    st.markdown(
        f"""<div class="aw-hero"><div>
        <h1>⛅ AgentWeather · {esc(config.CITY)}, {esc(config.COUNTRY)}</h1>
        <div class="sub">24-hour weather and air-quality forecast ·
        {config.LATITUDE:.4f}°N, {config.LONGITUDE:.4f}°E · all times Pakistan Standard Time (UTC+5)</div>
        <div style="margin-top:8px">{badges}</div></div>
        <div style="text-align:right"><div class="small-note">Forecast issued</div>
        <div style="font-size:1.1rem;font-weight:700">{esc(D.pkt(issue))}</div>
        <div class="small-note" style="margin-top:6px">Valid for</div>
        <div style="font-size:1.1rem;font-weight:700">{esc(D.pkt(target))}</div>
        <div class="small-note" style="margin-top:6px">Newest data hour: {esc(D.pkt(fresh['latest']))}
        ({esc(D.relative_age(fresh['latest']))})</div></div></div>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- 1. forecast
def card_html(card: dict) -> str:
    metric, value = card["metric"], card["forecast"]
    info = D.METRIC_INFO[metric]
    if value is None:
        big = '<div class="value">—</div>'
    elif metric == "wind_direction":
        big = (f'<div class="value"><span style="display:inline-block;transform:rotate({(value + 180) % 360:.0f}deg)">↑</span> '
               f'{value:.0f}<span class="unit">° from {D.compass_point(value)}</span></div>')
    else:
        big = f'<div class="value">{value:.{info.decimals}f}<span class="unit">{esc(info.unit)}</span></div>'
    chips = ""
    if metric == "aqi" and value is not None:
        label, colour = D.aqi_category(value)
        short = "Sensitive groups" if label.startswith("Unhealthy for") else label
        chips += f'<span class="chip" title="{esc(label)}" style="background:{colour}">{esc(short)}</span>'
    if card["severity"]:
        chips += f'<span class="chip" style="background:{D.SEVERITY_COLOR[card["severity"]]}">{SEVERITY_NAME[card["severity"]]}</span>'
    if card["delta"] is None:
        delta = '<div class="delta">no current reading</div>'
    else:
        arrow = "▲" if card["delta"] > 0.005 else "▼" if card["delta"] < -0.005 else "■"
        shown = f"{card['delta']:+.{info.decimals}f}"
        delta = f'<div class="delta">{arrow} {shown} vs now ({esc(D.fmt_value(metric, card["current"]))})</div>'
    version = f"v{card['version']}" if card["version"] is not None else ""
    rmse = f" · val RMSE {card['val_rmse']:.2f}" if card["val_rmse"] else ""
    sev = f" sev-{card['severity']}" if card["severity"] else ""
    return (f'<div class="card{sev}"><div class="label">{esc(card["label"])}</div>{big}{delta}<div class="chips">{chips}</div>'
            f'<div class="foot">{esc(card["model"])} {esc(version)}{esc(rmse)}</div></div>')


def hazard_banner(outputs: dict) -> None:
    hazards = outputs.get("hazards") or []
    if not hazards:
        st.markdown('<div class="hazard-banner clear"><b>No active hazards.</b> Every metric is inside its safe '
                    'range for the next 24 hours.</div>', unsafe_allow_html=True)
        return
    top = max(hazards, key=lambda h: D.SEVERITY_RANK.get(h.get("severity"), 0))
    colour = D.SEVERITY_COLOR.get(top.get("severity"), YELLOW)
    items = " · ".join(f"<b>{esc(h['label'])}</b> ({esc(h['severity'])}): {h['value']:.1f} {esc(h['unit'])}"
                       for h in hazards)
    st.markdown(f'<div class="hazard-banner" style="background:{colour}22;border-color:{colour}">'
                f'<b>{SEVERITY_NAME.get(top.get("severity"), "")} in force.</b> {items}</div>', unsafe_allow_html=True)


def metric_thresholds(metric: str) -> list:
    out = []
    for rule in rules.RULES:
        if rule.value_key == metric:
            out += [(sev, thr, rule.direction) for sev, thr in rule.levels]
    return out


def history_traces(fig, features, matured, outputs, metric, hours, row=None, col=None, compact=False):
    window = features.tail(hours)
    if window.empty:
        return
    info = D.METRIC_INFO[metric]
    kw = {} if row is None else {"row": row, "col": col}
    mode = "markers" if metric == "wind_direction" else "lines"
    fig.add_trace(go.Scatter(x=local(window["timestamp"]), y=window[metric], mode=mode, name="Observed",
                             line=dict(color=BLUE, width=2), marker=dict(color=BLUE, size=4),
                             showlegend=not compact or (row == 1 and col == 1),
                             hovertemplate=f"%{{y:.{info.decimals}f}} {info.unit}<extra>observed</extra>"), **kw)
    value = (outputs.get("forecast") or {}).get(metric)
    target = pd.to_datetime(outputs.get("target_time"), utc=True, errors="coerce")
    if value is not None and pd.notna(target):
        tx = local(target)
        if metric != "wind_direction":
            fig.add_trace(go.Scatter(x=[local(window["timestamp"].iloc[-1]), tx],
                                     y=[window[metric].iloc[-1], value], mode="lines", showlegend=False,
                                     line=dict(color=ORANGE, width=1.5, dash="dot"), hoverinfo="skip"), **kw)
        fig.add_trace(go.Scatter(x=[tx], y=[value], mode="markers", name="24h forecast",
                                 marker=dict(color=ORANGE, size=11, symbol="diamond", line=dict(color="#0b1020", width=1.5)),
                                 showlegend=not compact or (row == 1 and col == 1),
                                 hovertemplate=f"%{{y:.{info.decimals}f}} {info.unit}<extra>24h forecast</extra>"), **kw)
    if not compact and matured is not None and not matured.empty:
        past = matured[(matured["metric"] == metric) & (matured["target_time"] >= window["timestamp"].min())]
        if not past.empty:
            fig.add_trace(go.Scatter(x=local(past["target_time"]), y=past["forecast"], mode="markers",
                                     name="Past forecasts", marker=dict(color=ORANGE, size=6, symbol="circle-open"),
                                     hovertemplate=f"%{{y:.{info.decimals}f}} {info.unit}<extra>past forecast</extra>"), **kw)


def forecast_figure(b: dict, metric: str, hours: int) -> go.Figure:
    info = D.METRIC_INFO[metric]
    fig = go.Figure()
    history_traces(fig, b["features"], b["matured"], b["outputs"], metric, hours)
    for severity, threshold, direction in metric_thresholds(metric):
        fig.add_hline(y=threshold, line=dict(color=D.SEVERITY_COLOR[severity], width=1, dash="dash"),
                      annotation_text=f"{severity} {'≥' if direction == 'above' else '≤'} {threshold:g}",
                      annotation_font=dict(color=D.SEVERITY_COLOR[severity], size=10), annotation_position="top left")
    fig.update_yaxes(title_text=f"{info.label} ({info.unit})" if info.unit else info.label)
    fig.update_xaxes(tickformat="%a %d %b %H:%M")
    if metric == "wind_direction":
        fig.update_yaxes(range=[0, 360], tickvals=[0, 90, 180, 270, 360],
                         ticktext=["N 0°", "E 90°", "S 180°", "W 270°", "N 360°"])
    return style_fig(fig, 380)


def small_multiples(b: dict, hours: int) -> go.Figure:
    titles = [f"{D.METRIC_INFO[m].label} ({D.METRIC_INFO[m].unit})" if D.METRIC_INFO[m].unit else D.METRIC_INFO[m].label
              for m in D.METRICS]
    fig = make_subplots(rows=4, cols=2, subplot_titles=titles, vertical_spacing=0.1, horizontal_spacing=0.07)
    for i, metric in enumerate(D.METRICS):
        history_traces(fig, b["features"], None, b["outputs"], metric, hours, row=i // 2 + 1, col=i % 2 + 1, compact=True)
    fig.update_annotations(font=dict(size=12, color=MUTED))
    fig.update_xaxes(tickformat="%a %d", nticks=4)
    return style_fig(fig, 900).update_layout(hovermode="closest")


def system_tiles(b: dict, hops: dict | None) -> None:
    outputs, quality = b["outputs"], b["quality"]
    fresh = D.freshness(b["features"])
    cards = D.forecast_cards(outputs, b["features"])
    v2 = [c["label"] for c in cards if (c["version"] or 1) >= 2]
    errors = outputs.get("errors") or []
    llm = outputs.get("llm") or {}
    cols = st.columns(4)
    q = quality["latest"]
    cols[0].markdown(tile("Data quality · latest hour", f"{q:.0f}<span class='unit'>/ 100</span>" if q is not None else "—",
                          f"7-day mean {quality['mean_7d']:.1f} · {quality['imputed_cells_7d']} imputed · "
                          f"{quality['fallback_cells_7d']} fallback cells" if quality["mean_7d"] is not None
                          else "no feature rows yet"), unsafe_allow_html=True)
    cols[1].markdown(tile("Data freshness", f"{fresh['age_hours']:.1f} h old" if fresh["age_hours"] is not None else "—",
                          f"status: {esc(fresh['status'])} · hourly runs expected"), unsafe_allow_html=True)
    cols[2].markdown(tile("Champion models", f"{len(cards) - sum(c['model'] == '—' for c in cards)} of {len(cards)} loaded",
                          (f"{len(v2)} promoted to v2 or later" if v2 else "no promotions yet")), unsafe_allow_html=True)
    run_mode = outputs.get("mode") or "—"
    cols[3].markdown(tile("Last agent run", esc(D.relative_age(pd.to_datetime(outputs.get("updated_at"), utc=True, errors="coerce"))),
                          f"{esc(run_mode)} run · {len(errors)} errors · {llm.get('failed', 0)}/{llm.get('calls', 0)} Groq calls failed"),
                  unsafe_allow_html=True)
    if hops is not None and not hops.get("ok"):
        st.warning(f"Hopsworks live read skipped: {hops.get('error')}. Showing the committed local copy instead.")


def render_forecast(b: dict, hops: dict | None) -> None:
    outputs = b["outputs"]
    if not outputs.get("forecast"):
        st.info("No forecast has been published yet. The first hourly workflow run will create it.")
        return
    hazard_banner(outputs)
    cards = D.forecast_cards(outputs, b["features"])
    for row in (cards[:4], cards[4:]):
        cols = st.columns(4)
        for col, card in zip(cols, row):
            col.markdown(card_html(card), unsafe_allow_html=True)
        st.write("")
    system_tiles(b, hops)
    st.subheader("Time-series charts")
    choice = st.pills("Metric", ["All metrics", *D.METRICS], default="All metrics", key="chart_metric",
                      format_func=lambda m: m if m == "All metrics" else D.METRIC_INFO[m].short) or "All metrics"
    window = st.pills("Window", ["24 h", "3 days", "7 days", "14 days"], default="3 days", key="chart_window") or "3 days"
    hours = {"24 h": 24, "3 days": 72, "7 days": 168, "14 days": 336}[window]
    if b["features"].empty:
        st.info("No observed data available for the charts yet.")
    elif choice == "All metrics":
        st.plotly_chart(small_multiples(b, hours), key="fig_all")
        st.caption("Blue = observed hourly values, orange diamond = the 24-hour-ahead forecast. Wind direction is "
                   "shown as points because a compass angle wraps around at 360°.")
    else:
        st.plotly_chart(forecast_figure(b, choice, hours), key=f"fig_{choice}")
        extra = ("Hollow orange circles are earlier forecasts at the hour they were meant for; dashed lines are the "
                 "alert thresholds of the rule engine." if not b["matured"].empty else
                 "Dashed lines are the alert thresholds of the rule engine. Earlier forecasts appear here once they mature (24 h).")
        st.caption(extra)


# --------------------------------------------------------------------------- 2. broadcast
def render_broadcast(b: dict) -> None:
    outputs = b["outputs"]
    report = outputs.get("report") or {}
    text = (report.get("text") or "").strip()
    st.subheader("Weather broadcast")
    if not text:
        st.info("The Weather Report Agent has not written a report yet. It runs once a day (00:00 UTC) and whenever a new alert appears.")
    else:
        parts = [p.strip() for p in text.split("\n") if p.strip()]
        headline, body = parts[0], parts[1:]
        source = report.get("source", "")
        trigger = {"daily": "Daily bulletin", "new_alert": "Special bulletin · new alert"}.get(report.get("trigger"), "Bulletin")
        generated = pd.to_datetime(report.get("generated_at"), utc=True, errors="coerce")
        writer = pill("Written by Groq LLM", "llm") if source == "llm" else pill("Template fallback", "tmpl")
        paras = "".join(f"<p>{esc(p)}</p>" for p in body)
        st.markdown(f"""<div class="news"><div><span class="ribbon">LIVE</span>
            <span class="meta">{esc(trigger)} · {esc(config.CITY)} · issued {esc(D.pkt(generated))}</span></div>
            <h2>{esc(headline)}</h2>{paras}<div style="margin-top:8px">{writer}
            {pill("Numbers checked against the forecast", "info")}</div></div>""", unsafe_allow_html=True)
        if source != "llm" and report.get("reason"):
            st.caption(f"Template used because: {report['reason']}")

    st.subheader("Current advisory")
    alert = outputs.get("alert") or {}
    texts = alert.get("texts") or {}
    if not texts:
        st.success("No advisory is in force. Mild conditions are forecast, so the Alert Agent has nothing to warn about.")
    else:
        issued = pd.to_datetime(alert.get("issued_at"), utc=True, errors="coerce")
        score = alert.get("quality_score")
        bits = pill("Groq LLM" if alert.get("source") == "llm" else "Template fallback",
                    "llm" if alert.get("source") == "llm" else "tmpl")
        bits += pill(f"Issued {D.pkt(issued)}", "info")
        if score is not None:
            bits += pill(f"Judge quality score {score:.1f}/100", "live" if score >= rules_pass() else "delayed")
        st.markdown(bits, unsafe_allow_html=True)
        cols = st.columns(3)
        for col, audience in zip(cols, rules.AUDIENCES):
            col.markdown(f'<div class="advice"><div class="who">{esc(rules.AUDIENCE_TITLE[audience])}</div>'
                         f'<p>{esc(texts.get(audience, ""))}</p></div>', unsafe_allow_html=True)
        st.caption("An advisory keeps its wording until the set of hazards changes, so its numbers are the ones "
                   "from the hour it was issued and can differ slightly from the live cards above.")
    past = b["reports"]
    if len(past) > 1:
        with st.expander(f"Earlier bulletins ({len(past) - 1})"):
            for rec in past.iloc[1:].itertuples():
                st.markdown(f"**{D.pkt(rec.time)}** · {rec.source}")
                st.write(rec.text)


def rules_pass() -> float:
    from src.agents.judge import PASS_SCORE
    return PASS_SCORE


# --------------------------------------------------------------------------- 3. simulator
def _init_sim_state(outputs: dict) -> None:
    defaults = simulator.slider_defaults(outputs)
    for spec in simulator.SLIDERS:
        st.session_state.setdefault(f"sim_{spec.key}", defaults[spec.key])


def _fmt(spec) -> str:
    return "%.0f" if spec.step >= 1 else "%.1f"


def _apply_preset(name: str) -> None:
    for key, value in simulator.PRESETS[name].items():
        st.session_state[f"sim_{key}"] = float(value)


def _reset_to_live(outputs: dict) -> None:
    for key, value in simulator.slider_defaults(outputs).items():
        st.session_state[f"sim_{key}"] = value


@st.fragment
def render_simulator(b: dict) -> None:
    outputs = b["outputs"]
    _init_sim_state(outputs)
    st.subheader("What-if hazard simulator")
    st.markdown("Drag the sliders to invent an extreme 24-hour forecast. **Run** sends it through the real LangGraph "
                "workflow (Forecast → **Alert** → Drift → Report) with `dry_run=True`: Groq drafts the advisory, the "
                "LLM-as-a-Judge audits it, and nothing is written to the production logs.")
    names = list(simulator.PRESETS)
    cols = st.columns(len(names) + 1)
    for col, name in zip(cols, names):
        col.button(name, key=f"preset_{name}", on_click=_apply_preset, args=(name,), width="stretch")
    cols[-1].button("Reset to live", key="preset_live", on_click=_reset_to_live, args=(outputs,), width="stretch")

    left, right = st.columns([2, 3], gap="large")
    values = {}
    with left:
        for spec in (s for s in simulator.SLIDERS if not s.advanced):
            values[spec.key] = st.slider(f"{spec.label} ({spec.unit})" if spec.unit else spec.label, spec.low, spec.high,
                                         step=spec.step, key=f"sim_{spec.key}", format=_fmt(spec))
        with st.expander("More inputs (rain amount, humidity, wind direction)"):
            for spec in (s for s in simulator.SLIDERS if s.advanced):
                values[spec.key] = st.slider(f"{spec.label} ({spec.unit})", spec.low, spec.high, step=spec.step,
                                             key=f"sim_{spec.key}", format=_fmt(spec))
        runs = st.session_state.get("sim_llm_runs", 0)
        run = st.button("Run Alert Agent (dry run)", type="primary", width="stretch", key="sim_run")
        run_note = st.empty()

    with right:
        hazards = simulator.preview_hazards({**simulator.base_forecast(outputs), **values})
        st.markdown("**Rule engine preview** (instant, no LLM)")
        if hazards:
            st.markdown(" ".join(
                f'<span class="pill" style="background:{D.SEVERITY_COLOR[h.severity]}33;color:{D.SEVERITY_COLOR[h.severity]};'
                f'border-color:{D.SEVERITY_COLOR[h.severity]}">{esc(h.label)} · {esc(h.severity)}</span>' for h in hazards),
                unsafe_allow_html=True)
        else:
            st.markdown(pill("No hazard triggered", "live"), unsafe_allow_html=True)

        if run:
            allow_llm = runs < MAX_SIM_LLM_RUNS
            client = GroqClient(enabled=allow_llm)
            with st.spinner("Running the LangGraph workflow in dry-run mode..."):
                st.session_state["sim_result"] = simulator.simulate(values, client)
                st.session_state["sim_inputs"] = dict(values)
            if allow_llm:
                runs += 1
                st.session_state["sim_llm_runs"] = runs
        run_note.caption(f"Live Groq runs this session: {runs}/{MAX_SIM_LLM_RUNS}. Past the limit the same workflow "
                         "runs with the template fallback only.")
        result = st.session_state.get("sim_result")
        if result is None:
            st.info("Pick a preset or move a slider, then press **Run Alert Agent (dry run)**.")
        else:
            _render_sim_result(result)


def _render_sim_result(state: dict) -> None:
    s = simulator.summarise(state)
    iso = state["isolation"]
    stale = st.session_state.get("sim_inputs") != {k: st.session_state.get(f"sim_{k}") for k in st.session_state.get("sim_inputs", {})}
    if stale:
        st.caption("Sliders changed since this result. Press Run to refresh it.")
    head = pill("Groq LLM draft", "llm") if s["source"] == "llm" else pill(
        "Template fallback" if s["source"] == "template" else "No alert", "tmpl")
    score = s["quality"]
    if score is not None:
        head += pill(f"alert_quality_score {score:.1f}/100", "live" if score >= rules_pass() else "delayed")
    head += pill(f"{state['elapsed_s']:.1f}s", "info")
    st.markdown(head, unsafe_allow_html=True)
    if s["reason"]:
        st.caption(f"Why the template: {s['reason']}")
    if not s["hazards"]:
        st.success("No hazards in this scenario. The Alert Agent drafted an all-clear advisory.")
    for audience in rules.AUDIENCES:
        text = s["texts"].get(audience)
        if text:
            st.markdown(f'<div class="advice" style="margin-bottom:8px"><div class="who">{esc(rules.AUDIENCE_TITLE[audience])}'
                        f'</div><p>{esc(text)}</p></div>', unsafe_allow_html=True)
    audit = s["audit"] or {}
    if audit:
        c = st.columns(4)
        c[0].metric("Quality score", f"{audit.get('alert_quality_score', 0):.1f}")
        c[1].metric("Grounding", f"{audit.get('grounding_score', 0):.0f}%", help="Share of quoted numbers that exist in the forecast or rules.")
        c[2].metric("Numbers checked", audit.get("numbers_checked", 0))
        judge_score = audit.get("llm_score")
        c[3].metric("LLM judge", "n/a" if judge_score is None else f"{judge_score:.0f}")
        issues = [str(n) for n in audit.get("notes", [])]
        if audit.get("ungrounded_numbers"):
            st.error(f"Invented values caught by the auditor: {audit['ungrounded_numbers']}")
        if issues:
            with st.expander("Judge notes"):
                for note in issues:
                    st.write("• " + note)
    if s["report"]:
        with st.expander("Simulated news bulletin"):
            st.write(s["report"])
            st.caption(f"Writer: {s['report_source']}")
    if s["errors"]:
        st.warning("; ".join(map(str, s["errors"])))
    calls = state.get("calls")
    if calls is not None and not calls.empty:
        with st.expander(f"LLM calls of this simulation ({len(calls)}, held in memory only)"):
            st.dataframe(calls[["agent", "model", "latency_ms", "status", "error"]], hide_index=True)
    ok = iso["untouched"]
    st.markdown(pill("Production logs untouched ✓" if ok else "Production files changed ✗", "live" if ok else "stale"),
                unsafe_allow_html=True)
    with st.expander("Isolation proof (sha256 of the production files before and after)"):
        st.json({"identical_before_and_after": ok, "rows_persisted_by_run": iso["persisted"],
                 "before": iso["before"], "after": iso["after"]})


# --------------------------------------------------------------------------- 4. agent activity
def render_agents(b: dict) -> None:
    ops, llm, drift = b["ops"], b["llm"], b["drift"]
    st.subheader("Agent activity and MLOps observability")
    cols = st.columns(6)
    q = ops["alert_quality_mean"]
    tiles = [("Alerts fired", f"{ops['alerts_fired']}", f"{ops['alerts_from_llm']} Groq · {ops['alerts_from_template']} template"),
             ("Mean alert quality", "—" if q is None else f"{q:.1f}", f"judge score, n={ops['alert_quality_n']}, pass ≥ {rules_pass():.0f}"),
             ("Groq calls", f"{ops['llm_calls']}", f"{ops['llm_failed']} failed ({ops['llm_failure_rate_pct']:.1f}%)"),
             ("Drift events", f"{ops['drift_events']}", f"{ops['data_drift_events']} data · {ops['model_drift_events']} model"),
             ("Retrains triggered", f"{ops['retrains_triggered']}", "only model drift or severe data drift"),
             ("Forecast runs", f"{ops['hourly_forecast_runs']}", f"{ops['matured_forecasts']} matured vs actuals")]
    for col, (t, v, s) in zip(cols, tiles):
        col.markdown(tile(t, v, s), unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["Alerts and judge scores", "Drift detection", "LLM call log", "Live forecast skill"])
    with t1:
        alerts = b["alerts"]
        if alerts.empty:
            st.success("No alerts have been fired yet. That is expected on mild days.")
        else:
            view = alerts.assign(time=alerts["time"].map(D.pkt), source=alerts["source"].map(
                {"llm": "Groq LLM", "template": "Template"}).fillna(alerts["source"]))
            st.dataframe(view.rename(columns={"time": "Issued", "signature": "Hazards", "source": "Writer",
                                              "quality_score": "Judge score", "public_text": "Public advisory"}),
                         hide_index=True, column_config={"Judge score": st.column_config.ProgressColumn(
                             "Judge score", min_value=0, max_value=100, format="%.1f")})
        scores = b["calls"]
        scores = scores[(scores["agent"] == "alert_agent") & scores["alert_quality_score"].notna()]
        if len(scores) >= 2:
            fig = go.Figure(go.Scatter(x=local(scores["timestamp"]), y=scores["alert_quality_score"], mode="lines+markers",
                                       line=dict(color=BLUE, width=2), name="alert_quality_score"))
            fig.add_hline(y=rules_pass(), line=dict(color=YELLOW, dash="dash", width=1),
                          annotation_text="pass threshold", annotation_font=dict(color=YELLOW, size=10))
            fig.update_yaxes(range=[0, 105], title_text="alert_quality_score")
            st.plotly_chart(style_fig(fig, 280), key="fig_quality")
        elif not scores.empty:
            st.caption("The quality-over-time chart appears once two alerts have been audited.")
        st.caption("Score = 55 grounding + 20 hazard coverage + 10 audience coverage + 15 LLM judge. Any invented number "
                   "caps it at 60, and the Groq draft is replaced by the template.")

    with t2:
        data_drift = (b["outputs"].get("drift") or {}).get("data_drift") or {}
        if data_drift:
            names = list(data_drift)
            psi = [data_drift[m]["psi"] for m in names]
            colours = [D.SEVERITY_COLOR["severe"] if v >= PSI_SEVERE else YELLOW if v >= PSI_THRESHOLD else GREEN for v in psi]
            fig = go.Figure(go.Bar(x=[D.METRIC_INFO[m].short for m in names], y=psi, marker_color=colours,
                                   hovertemplate="PSI %{y:.2f}<extra></extra>"))
            fig.add_hline(y=PSI_THRESHOLD, line=dict(color=YELLOW, dash="dash", width=1), annotation_text="drift 0.25",
                          annotation_font=dict(color=YELLOW, size=10))
            fig.add_hline(y=PSI_SEVERE, line=dict(color=D.SEVERITY_COLOR["severe"], dash="dash", width=1),
                          annotation_text="severe 1.0", annotation_font=dict(color=D.SEVERITY_COLOR["severe"], size=10))
            fig.update_yaxes(title_text="Population Stability Index")
            st.plotly_chart(style_fig(fig, 300).update_layout(hovermode="closest"), key="fig_psi")
            st.caption("Data drift compares the newest 14 days with the 28 days before them. Islamabad's weather is "
                       "non-stationary, so a retrain needs model drift or severe drift (PSI ≥ 1.0) in at least 5 metrics.")
        else:
            st.info("No drift report yet.")
        model_rows = []
        mature_counts = b["matured"].groupby("metric").size().to_dict() if not b["matured"].empty else {}
        model_drift = (b["outputs"].get("drift") or {}).get("model_drift") or {}
        for metric in D.METRICS:
            md = model_drift.get(metric)
            model_rows.append({"Metric": D.METRIC_INFO[metric].label, "Matured forecasts": int(mature_counts.get(metric, 0)),
                               "Rolling RMSE": None if not md else md["rolling_rmse"],
                               f"Limit ({MODEL_DRIFT_RATIO}× val RMSE)": None if not md else md["threshold"],
                               "Status": "drifted" if md and md["drifted"] else "ok" if md else
                               f"waiting ({mature_counts.get(metric, 0)}/{MIN_MATURED_FORECASTS})"})
        st.markdown("**Model drift** (rolling error of the last 72 h versus validation error)")
        st.dataframe(pd.DataFrame(model_rows), hide_index=True)
        events = b["drift_log"]
        if not events.empty:
            view = events.sort_values("timestamp", ascending=False).head(60).copy()
            view["timestamp"] = view["timestamp"].map(D.pkt)
            st.markdown("**Drift event log**")
            st.dataframe(view[["timestamp", "metric", "drift_type", "score", "threshold", "action_taken"]], hide_index=True)

    with t3:
        calls = b["calls"]
        if calls.empty:
            st.info("No Groq calls have been logged yet.")
        else:
            c = st.columns(3)
            c[0].metric("Calls", llm["calls"])
            c[1].metric("Failed", f"{llm['failed']} ({llm['failure_rate_pct']:.1f}%)")
            c[2].metric("Mean latency", "—" if llm["mean_latency_ms"] is None else f"{llm['mean_latency_ms']:.0f} ms")
            failed = calls[calls["status"].astype(str) != "success"]
            if failed.empty:
                st.success("No failed LLM calls so far. Every failure is retried 3 times and, if it persists, the "
                           "template fallback is published and the failure is logged here.")
            else:
                st.error(f"{len(failed)} failed LLM call(s). Statuses: {llm['by_status']}")
                st.dataframe(failed.sort_values("timestamp", ascending=False)[["timestamp", "agent", "model", "latency_ms", "status", "error"]],
                             hide_index=True)
            by_agent = llm["by_agent"]
            if not by_agent.empty:
                fig = go.Figure(go.Bar(x=by_agent["agent"], y=by_agent["mean_latency_ms"], marker_color=BLUE,
                                       hovertemplate="%{y:.0f} ms<extra></extra>"))
                fig.update_yaxes(title_text="mean latency (ms)")
                st.plotly_chart(style_fig(fig, 260).update_layout(hovermode="closest"), key="fig_latency")
            show_all = st.toggle("Show every call", value=False, key="show_all_calls")
            if show_all:
                view = calls.sort_values("timestamp", ascending=False).copy()
                view["timestamp"] = view["timestamp"].map(D.pkt)
                st.dataframe(view[["timestamp", "agent", "model", "latency_ms", "status", "alert_quality_score", "error"]],
                             hide_index=True)

    with t4:
        skill = b["skill"]
        if skill.empty:
            st.info("Live skill appears once the first forecasts mature, 24 hours after they were issued. It compares "
                    "each forecast with what actually happened and with the 24h naive baseline.")
        else:
            view = skill.assign(metric=skill["metric"].map(lambda m: D.METRIC_INFO[m].label))
            st.dataframe(view.rename(columns={"metric": "Metric", "n": "Forecasts", "rmse": "Live RMSE",
                                              "naive_rmse": "Naive RMSE", "improvement_pct": "Gain vs naive (%)"}),
                         hide_index=True)


# --------------------------------------------------------------------------- 5. EDA and explainability
def render_eda(b: dict) -> None:
    paths = D.Paths()
    st.subheader("EDA, model benchmarks and explainability")
    tab_eda, tab_models, tab_xai = st.tabs(["EDA", "Models and benchmarks", "SHAP and LIME"])

    with tab_eda:
        eda = b["eda"]
        if eda:
            cov, qual = eda.get("coverage", {}), eda.get("quality", {})
            c = st.columns(4)
            c[0].metric("Hourly rows", f"{cov.get('rows', 0):,}")
            c[1].metric("Missing hours", cov.get("missing_hours", 0))
            c[2].metric("Mean data quality", f"{qual.get('mean_quality', 0):.0f}/100")
            c[3].metric("Imputed cells", f"{qual.get('imputed_cells', 0)}")
            rows = []
            for metric in D.METRICS:
                m = eda.get("metrics", {}).get(metric)
                if m:
                    out = m.get("outliers_iqr", {})
                    rows.append({"Metric": D.METRIC_INFO[metric].label, "Mean": m["mean"], "Std": m["std"], "Median": m["median"],
                                 "P95": m["p95"], "Skew": m["skew"], "IQR outliers %": out.get("pct"),
                                 "Peak hour (UTC)": m.get("diurnal_peak_hour_utc"), "ADF p": m.get("adf_pvalue")})
            nc = st.column_config.NumberColumn
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                "Mean": nc(format="%.2f"), "Std": nc(format="%.2f"), "Median": nc(format="%.2f"), "P95": nc(format="%.2f"),
                "Skew": nc(format="%.2f"), "IQR outliers %": nc(format="%.1f"), "ADF p": nc(format="%.2g")})
            wind = eda.get("metrics", {}).get("wind_direction", {})
            if wind.get("circular_mean_deg") is not None:
                st.caption(f"Wind direction is circular: the circular mean is {wind['circular_mean_deg']:.0f}° "
                           f"(resultant length {wind['resultant_length']:.2f}, so the direction is only weakly concentrated). "
                           "An ordinary mean of angles would be meaningless, so the models use sin and cos.")
        names = [(f, t, c) for f, t, c in D.EDA_FIGURES if D.figure_if_exists(paths.eda_figures, f)]
        if names:
            pick = st.pills("Figure", [t for _, t, _ in names], default=names[0][1], key="eda_pick") or names[0][1]
            file, title, caption = next((f, t, c) for f, t, c in names if t == pick)
            st.image(str(paths.eda_figures / file), caption=caption, width="stretch")
        else:
            st.info("EDA figures are generated by `python -m src.training.eda` and committed under report/figures/eda.")

    with tab_models:
        bench = b["benchmarks"]
        if bench.empty:
            st.info("The benchmark table appears after the first training run.")
        else:
            pivot = bench.pivot_table(index="metric", columns="model_label", values="val_rmse")
            order = [c for c in ("24h naive baseline", "SARIMAX", "Random Forest", "PyTorch MLP") if c in pivot.columns]
            pivot = pivot.reindex([m for m in D.METRICS if m in pivot.index])[order]
            winner = pivot[[c for c in order if c != "24h naive baseline"]].dropna(how="all").idxmin(axis=1)
            table = pivot.copy()
            table["Champion"] = winner
            gain = bench[bench["kind"] == "model"].groupby("metric")["rmse_improvement_vs_naive_pct"].max().reindex(pivot.index)
            table["Best gain vs naive (%)"] = gain
            table.index = [D.METRIC_INFO[m].label for m in table.index]
            st.markdown("**Validation RMSE** (lower is better; last 28 days, 24-hour embargo before them)")
            st.dataframe(table.style.format({c: "{:.3f}" for c in order} | {"Best gain vs naive (%)": "{:+.1f}"})
                         .highlight_min(axis=1, subset=[c for c in order if c != "24h naive baseline"], color="#0b5d4a"))
            st.caption("A model must beat the naive baseline and the current champion on validation RMSE to be promoted. "
                       "SARIMAX is worse than naive for temperature, and precipitation and wind direction have R² near zero: "
                       "they are hard to forecast 24 hours ahead from hourly data alone.")
            image = D.figure_if_exists(paths.report / "figures", "model_comparison.png")
            if image:
                st.image(str(image), caption="RMSE improvement over the 24h naive baseline, per metric and model family.", width="stretch")
            versions = b["versions"]
            if not versions.empty:
                st.markdown("**Model Registry versions**")
                view = versions.copy()
                view["registered_at"] = view["registered_at"].map(D.pkt)
                st.dataframe(view[["metric", "version", "family", "val_rmse", "val_r2", "champion", "registered_at"]],
                             hide_index=True)

    with tab_xai:
        explain = b["explain"].get("metrics", {})
        if not explain:
            st.info("SHAP and LIME outputs appear after the first training run.")
            return
        metric = st.segmented_control("Metric", D.METRICS, default="aqi", key="xai_metric",
                                      format_func=lambda m: D.METRIC_INFO[m].short) or "aqi"
        info = explain.get(metric, {})
        st.markdown(f"**{D.METRIC_INFO[metric].label}** · explained model: {esc(info.get('explained_model', info.get('model_family', '—')))}")
        top = info.get("global_top") or []
        if top:
            top = top[:12][::-1]
            fig = go.Figure(go.Bar(x=[t["mean_abs_shap"] for t in top], y=[t["feature"] for t in top], orientation="h",
                                   marker_color=BLUE, hovertemplate="%{x:.3f}<extra></extra>"))
            fig.update_xaxes(title_text="mean |SHAP| (impact on the forecast, in the metric's own unit)")
            st.plotly_chart(style_fig(fig, 380).update_layout(hovermode="closest"), key=f"fig_shap_{metric}")
        c = st.columns(3)
        for col, (suffix, title) in zip(c, (("shap_global", "SHAP: global"), ("shap_local", "SHAP: this forecast"),
                                            ("lime_local", "LIME: this forecast"))):
            path = D.figure_if_exists(paths.explain_figures, f"{metric}_{suffix}.png")
            if path:
                col.image(str(path), caption=title, width="stretch")
        st.caption("Lag and rolling features dominate: tomorrow's weather is mostly predicted by today's, which is why the "
                   "24h naive baseline is a strong opponent. SHAP gives each feature's share of the forecast; LIME fits a "
                   "small linear model around this one forecast as an independent cross-check.")


# --------------------------------------------------------------------------- 6. Q&A chat
@st.fragment
def render_chat(b: dict) -> None:
    st.subheader("Ask the forecast")
    st.caption("Answers come only from the latest artifacts (forecast, hazards, advisory, data quality and EDA). If Groq "
               "is unavailable, or its answer quotes anything not in those artifacts, a rule-based answer is shown instead.")
    history = st.session_state.setdefault("qa_history", [])
    asked = st.session_state.get("qa_count", 0)
    cards = D.forecast_cards(b["outputs"], b["features"])

    def ask(question: str) -> None:
        client = GroqClient(enabled=asked < MAX_QA_QUESTIONS)
        result = qa.answer_question(question, b["outputs"], cards, b["quality"], b["eda"], client)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result["answer"], "source": result["source"], "reason": result["reason"]})
        st.session_state["qa_count"] = asked + 1

    if not history:
        cols = st.columns(len(qa.SUGGESTED_QUESTIONS))
        for i, (col, question) in enumerate(zip(cols, qa.SUGGESTED_QUESTIONS)):
            if col.button(question, key=f"qa_s{i}", width="stretch"):
                ask(question)
                st.rerun(scope="fragment")
    for message in history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                tag = "Groq LLM, grounded" if message.get("source") == "llm" else "Rule-based answer"
                extra = f" ({message['reason']})" if message.get("reason") and message.get("source") != "llm" else ""
                st.caption(tag + extra)
    prompt = st.chat_input("Ask about tomorrow's weather or air quality", key="qa_input")
    if prompt:
        ask(prompt)
        st.rerun(scope="fragment")
    st.caption(f"Questions this session: {asked}/{MAX_QA_QUESTIONS} with Groq; after that the rule-based answers continue.")


# --------------------------------------------------------------------------- main
def main() -> None:
    _load_secrets()
    st.markdown(CSS, unsafe_allow_html=True)
    paths = D.Paths()

    with st.sidebar:
        st.markdown(f"### ⛅ AgentWeather\n{config.CITY}, {config.COUNTRY}")
        use_hops = st.toggle("Read live from Hopsworks (experimental)", value=False, key="use_hops",
                             help="Off by default. The committed repo data is always available and is refreshed by "
                                  "GitHub Actions every hour. On, the page tries Hopsworks with a 25 second limit and "
                                  "falls back automatically.")
        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.markdown(f"[GitHub repository]({REPO_URL})  \n[Workflow runs]({REPO_URL}/actions)")
        st.caption("Forecasts, alerts and drift checks run unattended on GitHub Actions. This page only reads their output.")

    hops = load_hopsworks() if use_hops else None
    bundle = load_bundle(_signature(paths))
    if hops and hops.get("ok"):
        bundle = dict(bundle)
        features = hops["features"].copy()
        features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
        bundle["features"] = features.sort_values("timestamp").tail(24 * 30).reset_index(drop=True)
        tables = hops["tables"]
        for key, name in (("ledger", "forecast_ledger"), ("calls", "agent_call_log"), ("drift_log", "drift_log")):
            if name in tables and not tables[name].empty:
                bundle[key] = D._normalise_table(tables[name].copy(), name)

    render_header(bundle, hops)
    tabs = st.tabs(["Forecast", "Broadcast", "What-if simulator", "Agent activity", "EDA and models", "Ask the forecast"])
    with tabs[0]:
        render_forecast(bundle, hops)
    with tabs[1]:
        render_broadcast(bundle)
    with tabs[2]:
        render_simulator(bundle)
    with tabs[3]:
        render_agents(bundle)
    with tabs[4]:
        render_eda(bundle)
    with tabs[5]:
        render_chat(bundle)


main()
