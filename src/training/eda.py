"""Exploratory data analysis for the AgentWeather feature table.

Reads the backfilled hourly dataset through the unified storage layer, saves
publication-ready figures to ``report/figures/eda/`` and writes a machine-readable
``report/eda_summary.json`` that the dashboard and the final report reuse.

    python -m src.training.eda
    python -m src.training.eda --local-only
"""
from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src import config  # noqa: E402
from src.training import common  # noqa: E402

logger = logging.getLogger("agentweather.eda")

EDA_DIR = common.FIG_DIR / "eda"
SUMMARY_PATH = common.REPORT_DIR / "eda_summary.json"

# Validated categorical slots 1-3 (blue, orange, aqua) and the blue<->red diverging pair.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#efefef", "#c4302f"])

LABELS = {
    "aqi": "AQI",
    "temperature_c": "Temperature (°C)",
    "precipitation_mm": "Precipitation (mm)",
    "rain_probability_pct": "Rain probability (%)",
    "humidity_pct": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed": "Wind speed (m/s)",
    "wind_direction": "Wind direction (°)",
}
METRICS = list(config.RAW_METRICS)
# matplotlib 3.10 renamed boxplot(vert=False) to orientation="horizontal"; support both.
_HORIZONTAL = {"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10) else {"vert": False}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "font.size": 9,
            "figure.dpi": 100,
            "savefig.dpi": 160,
        }
    )


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _grid(n: int = 8, cols: int = 4, height: float = 2.7):
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, height * rows))
    return fig, np.atleast_1d(axes).ravel()


# ----------------------------------------------------------------------------- statistics
def iqr_outliers(series: pd.Series) -> dict:
    """Tukey fences (1.5 x IQR). Outliers are reported, never removed: storms and smog
    spikes are exactly the events the system is meant to forecast."""
    s = series.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lo) | (s > hi)
    return {"lower_fence": float(lo), "upper_fence": float(hi), "n": int(mask.sum()), "pct": float(100 * mask.mean())}


def circular_summary(degrees: pd.Series) -> dict:
    """Mean direction and concentration of wind direction (an arithmetic mean is wrong for angles)."""
    rad = np.deg2rad(degrees.dropna().to_numpy(dtype=float))
    s, c = np.sin(rad).mean(), np.cos(rad).mean()
    return {
        "circular_mean_deg": float(np.rad2deg(np.arctan2(s, c)) % 360),
        "resultant_length": float(np.hypot(s, c)),   # 1 = one fixed direction, 0 = uniform
    }


def adf_pvalue(series: pd.Series) -> Optional[float]:
    try:
        from statsmodels.tsa.stattools import adfuller

        s = series.dropna().to_numpy(dtype=float)
        if len(s) < 100 or np.allclose(s, s[0]):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(adfuller(s, autolag="AIC")[1])
    except Exception:  # statsmodels missing or ADF failed - the figure set must still build
        return None


def metric_summary(df: pd.DataFrame, metric: str) -> dict:
    s = df[metric]
    out = {
        "count": int(s.notna().sum()),
        "missing": int(s.isna().sum()),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p05": float(s.quantile(0.05)),
        "median": float(s.median()),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
        "skew": float(s.skew()),
        "outliers_iqr": iqr_outliers(s),
        "adf_pvalue": adf_pvalue(s),
    }
    by_hour = grouped_mean(df, metric, df["timestamp"].dt.hour)
    out["diurnal_peak_hour_utc"] = int(by_hour.idxmax())
    out["diurnal_trough_hour_utc"] = int(by_hour.idxmin())
    out["diurnal_amplitude"] = float(by_hour.max() - by_hour.min())
    by_month = grouped_mean(df, metric, df["timestamp"].dt.strftime("%Y-%m"))
    out["monthly_mean_range"] = [float(by_month.min()), float(by_month.max())]
    if metric == "wind_direction":
        out.update(circular_summary(s))
    if metric == "precipitation_mm":
        out["dry_hours_pct"] = float(100 * (s <= 0.0).mean())
    return out


def correlation_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the eight metrics; wind direction enters as its sin/cos pair
    because the raw angle wraps at 360 degrees."""
    cols = [m for m in METRICS if m != "wind_direction"] + ["wind_dir_sin", "wind_dir_cos"]
    return df[cols].corr()


def top_correlations(corr: pd.DataFrame, k: int = 6) -> list:
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            pairs.append({"a": a, "b": b, "r": float(corr.loc[a, b])})
    return sorted(pairs, key=lambda p: abs(p["r"]), reverse=True)[:k]


def quality_summary(df: pd.DataFrame) -> dict:
    q = df["data_quality_score"]
    cells = len(df) * len(METRICS)
    return {
        "rows": int(len(df)),
        "mean_quality": float(q.mean()),
        "min_quality": float(q.min()),
        "hours_below_100": int((q < 100).sum()),
        "hours_below_80": int((q < 80).sum()),
        "imputed_cells": int(df["imputed_count"].sum()),
        "imputed_cells_pct": float(100 * df["imputed_count"].sum() / max(cells, 1)),
        "fallback_cells": int(df["fallback_count"].sum()),
        "fallback_cells_pct": float(100 * df["fallback_count"].sum() / max(cells, 1)),
        "null_cells_in_raw_metrics": int(df[METRICS].isna().sum().sum()),
    }


def coverage_summary(df: pd.DataFrame) -> dict:
    ts = df["timestamp"]
    expected = int((ts.max() - ts.min()) / pd.Timedelta(hours=1)) + 1
    return {
        "start": ts.min().isoformat(),
        "end": ts.max().isoformat(),
        "rows": int(len(df)),
        "expected_hourly_rows": expected,
        "missing_hours": int(expected - ts.nunique()),
        "duplicate_timestamps": int(ts.duplicated().sum()),
        "rows_with_target": int(df["has_target"].sum()),
        "live_rows_without_target": int((~df["has_target"]).sum()),
    }


def grouped_mean(df: pd.DataFrame, metric: str, key) -> pd.Series:
    """Group mean of a metric; wind direction uses the circular mean (an arithmetic mean of
    angles is wrong: the average of 350 and 10 degrees is 0, not 180)."""
    if metric == "wind_direction":
        sin = df["wind_dir_sin"].groupby(key).mean()
        cos = df["wind_dir_cos"].groupby(key).mean()
        return pd.Series(np.rad2deg(np.arctan2(sin, cos)) % 360, index=sin.index)
    return df[metric].groupby(key).mean()


# ----------------------------------------------------------------------------- figures
def plot_distributions(df: pd.DataFrame, path: Path) -> str:
    fig, axes = _grid()
    for ax, metric in zip(axes, METRICS):
        s = df[metric].dropna()
        ax.hist(s, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
        out = iqr_outliers(s)
        ax.axvline(s.median(), color=INK, linewidth=1.2)
        ax.set_title(LABELS[metric])
        ax.set_ylabel("hours")
        ax.text(
            0.97, 0.95, f"median {s.median():.1f}\noutliers {out['pct']:.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=MUTED,
        )
    fig.suptitle("Distributions (vertical line = median; Tukey outliers kept, not removed)", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_boxplots(df: pd.DataFrame, path: Path) -> str:
    fig, axes = _grid()
    for ax, metric in zip(axes, METRICS):
        s = df[metric].dropna()
        ax.boxplot(
            s, **_HORIZONTAL, widths=0.5, patch_artist=True, flierprops={"marker": "o", "markersize": 2.5, "markerfacecolor": ORANGE, "markeredgecolor": ORANGE, "alpha": 0.5},
            boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE}, medianprops={"color": INK, "linewidth": 1.4},
            whiskerprops={"color": BLUE}, capprops={"color": BLUE},
        )
        ax.set_yticks([])
        ax.set_title(LABELS[metric])
        ax.grid(axis="y", visible=False)
    fig.suptitle("Outlier view (orange points lie beyond 1.5 x IQR)", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_diurnal(df: pd.DataFrame, path: Path) -> str:
    """Mean by UTC hour with an interquartile band. Islamabad is UTC+5, noted in the title."""
    fig, axes = _grid()
    hours = df["timestamp"].dt.hour
    for ax, metric in zip(axes, METRICS):
        mean = grouped_mean(df, metric, hours)
        if metric != "wind_direction":
            g = df[metric].groupby(hours)
            ax.fill_between(mean.index, g.quantile(0.25), g.quantile(0.75), color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(mean.index, mean.values, color=BLUE, linewidth=2)
        peak = int(mean.idxmax())
        ax.plot([peak], [mean.max()], "o", color=ORANGE, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.set_title(LABELS[metric] + (" - circular mean" if metric == "wind_direction" else ""))
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("hour (UTC)")
    fig.suptitle("Diurnal cycle: mean by hour, band = interquartile range, dot = peak (Islamabad local time = UTC+5)", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_seasonal(df: pd.DataFrame, path: Path) -> str:
    fig, axes = _grid()
    month = df["timestamp"].dt.strftime("%Y-%m")
    for ax, metric in zip(axes, METRICS):
        mean = grouped_mean(df, metric, month)
        x = np.arange(len(mean))
        if metric != "wind_direction":
            g = df[metric].groupby(month)
            ax.fill_between(x, g.quantile(0.1).values, g.quantile(0.9).values, color=BLUE, alpha=0.18, linewidth=0)
        ax.plot(x, mean.values, color=BLUE, linewidth=2, marker="o", markersize=4, markeredgecolor=SURFACE)
        ax.set_xticks(x[::2])
        ax.set_xticklabels([str(p)[2:] for p in mean.index[::2]], rotation=45, ha="right")
        ax.set_title(LABELS[metric])
    fig.suptitle("Seasonal cycle: monthly mean, band = 10th to 90th percentile", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_timeseries(df: pd.DataFrame, path: Path) -> str:
    """Daily mean of each metric across the whole history."""
    fig, axes = _grid(height=2.4)
    daily = df.set_index("timestamp")[METRICS].resample("D").mean()
    sc = df.set_index("timestamp")[["wind_dir_sin", "wind_dir_cos"]].resample("D").mean()
    daily["wind_direction"] = np.rad2deg(np.arctan2(sc["wind_dir_sin"], sc["wind_dir_cos"])) % 360
    for ax, metric in zip(axes, METRICS):
        ax.plot(daily.index, daily[metric], color=BLUE, linewidth=1.3, **({"linestyle": "none", "marker": "o", "markersize": 2.5} if metric == "wind_direction" else {}))
        ax.set_title(LABELS[metric])
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Daily mean over the full history", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


def plot_quality(df: pd.DataFrame, path: Path) -> str:
    """Missingness / imputation audit: data_quality_score trend plus cells imputed or taken
    from a fallback source per day."""
    daily = df.set_index("timestamp").resample("D").agg(
        {"data_quality_score": "mean", "imputed_count": "sum", "fallback_count": "sum"}
    )
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    top.plot(daily.index, daily["data_quality_score"], color=BLUE, linewidth=2)
    top.set_ylim(0, 105)
    top.axhline(100, color=GRID, linewidth=1)
    top.set_ylabel("data quality score")
    top.set_title("Data quality score, daily mean (100 = every cell from the primary source)")
    low = daily["data_quality_score"].idxmin()
    top.annotate(
        f"lowest day {daily['data_quality_score'].min():.1f}", (low, daily["data_quality_score"].min()),
        xytext=(10, -22), textcoords="offset points", fontsize=8, color=MUTED, arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    top.set_ylim(0, 110)
    width = 0.8
    bottom.bar(daily.index, daily["imputed_count"], width=width, color=BLUE, label="imputed cells", edgecolor=SURFACE, linewidth=0.4)
    bottom.bar(daily.index, daily["fallback_count"], width=width, bottom=daily["imputed_count"], color=ORANGE, label="fallback-source cells", edgecolor=SURFACE, linewidth=0.4)
    bottom.set_ylabel("cells per day")
    bottom.set_ylim(0, max(5.0, float((daily["imputed_count"] + daily["fallback_count"]).max()) * 1.15))
    if float((daily["imputed_count"] + daily["fallback_count"]).sum()) == 0:
        bottom.text(
            0.5, 0.5, "0 imputed cells, 0 fallback cells: the primary source answered every hour",
            transform=bottom.transAxes, ha="center", va="center", color=MUTED, fontsize=10,
        )
    bottom.set_title("Imputation and fallback audit (zero everywhere means the primary source never failed)")
    bottom.legend(frameon=False, loc="upper left", ncols=2)
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation(df: pd.DataFrame, path: Path) -> str:
    corr = correlation_frame(df)
    names = [LABELS.get(c, c.replace("wind_dir_", "wind dir ")) for c in corr.columns]
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_yticklabels(names)
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            value = corr.values[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(value) > 0.6 else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Pearson r")
    ax.set_title("Cross-metric correlation (wind direction as sin/cos)")
    fig.tight_layout()
    return _save(fig, path)


def plot_lag_correlation(df: pd.DataFrame, path: Path) -> str:
    """Autocorrelation of every metric out to 48 hours. Peaks at lag 24 justify both the
    24h persistence baseline and the seasonal period used by SARIMAX."""
    lags = np.arange(1, 49)
    fig, axes = _grid()
    for ax, metric in zip(axes, METRICS):
        s = df[metric].astype(float)
        if metric == "wind_direction":
            s = df["wind_dir_sin"].astype(float)
        acf = [s.autocorr(int(lag)) for lag in lags]
        ax.vlines(lags, 0, acf, color=BLUE, linewidth=2)
        ax.axvline(24, color=ORANGE, linewidth=1.2, linestyle="--")
        ax.set_title(LABELS[metric] if metric != "wind_direction" else "Wind direction (sin)")
        ax.set_xlabel("lag (hours)")
        ax.set_ylim(-0.4, 1.02)
    fig.suptitle("Autocorrelation to 48h (dashed = the 24h forecast horizon)", y=1.02, fontsize=12)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------------- driver
def run_eda(df: pd.DataFrame, out_dir: Path = EDA_DIR, summary_path: Path = SUMMARY_PATH) -> dict:
    """Build every figure and the JSON summary from a feature table; returns the summary."""
    if df is None or df.empty:
        raise ValueError("no data to analyse")
    _style()
    df = df.sort_values("timestamp").reset_index(drop=True)
    out_dir = Path(out_dir)
    figures = {
        "distributions": plot_distributions(df, out_dir / "distributions.png"),
        "outliers": plot_boxplots(df, out_dir / "outliers_boxplots.png"),
        "diurnal": plot_diurnal(df, out_dir / "diurnal_cycles.png"),
        "seasonal": plot_seasonal(df, out_dir / "seasonal_cycles.png"),
        "timeseries": plot_timeseries(df, out_dir / "daily_timeseries.png"),
        "quality": plot_quality(df, out_dir / "missingness_quality.png"),
        "correlation": plot_correlation(df, out_dir / "correlation_heatmap.png"),
        "autocorrelation": plot_lag_correlation(df, out_dir / "autocorrelation.png"),
    }
    corr = correlation_frame(df)
    summary = {
        "city": {"name": config.CITY, "lat": config.LATITUDE, "lon": config.LONGITUDE},
        "coverage": coverage_summary(df),
        "quality": quality_summary(df),
        "metrics": {m: metric_summary(df, m) for m in METRICS},
        "top_correlations": top_correlations(corr),
        "figures": figures,
    }
    common.write_json(summary_path, summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AgentWeather exploratory data analysis")
    p.add_argument("--local-only", action="store_true", help="read only the local parquet (skip Hopsworks)")
    p.add_argument("--out-dir", default=str(EDA_DIR))
    p.add_argument("--summary", default=str(SUMMARY_PATH))
    return p


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    from src.utils.storage import Storage

    storage = Storage(force_local=True if args.local_only else None)
    df = common.load_frame(storage)
    summary = run_eda(df, Path(args.out_dir), Path(args.summary))
    cov, q = summary["coverage"], summary["quality"]
    print(f"EDA complete: {cov['rows']} rows, {cov['start']} -> {cov['end']}")
    print(f"missing hours: {cov['missing_hours']}, mean data quality: {q['mean_quality']:.1f}")
    print(f"figures: {len(summary['figures'])} saved to {args.out_dir}")
    print(f"summary: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
