"""Train one model per target in each of the three families, benchmark them against the
24h naive baseline and run the champion-challenger registry.

    python -m src.training.train                      # all 8 targets, Hopsworks + local registry
    python -m src.training.train --local-only         # local registry only
    python -m src.training.train --metrics aqi,uv_index --families classical_random_forest

Promotion rule (strict): a model becomes champion only if its validation RMSE is lower
than BOTH the 24h naive baseline and the current champion, the champion being re-scored
on the same validation window. Otherwise nothing is registered and the previous champion
(or the naive baseline, if there is none) keeps serving.
"""
from __future__ import annotations

import argparse
import logging
import math
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src import config
from src.training import common
from src.training.common import (
    FIG_DIR,
    REPORT_DIR,
    TARGET_SPECS,
    Split,
    TargetSpec,
    chronological_split,
    feature_columns,
    finalise_predictions,
    load_frame,
    naive_baseline,
    regression_metrics,
    truth_in_units,
    write_json,
)
from src.utils.storage import PROMOTION_MARGIN
from src.training.models import FAMILIES, artifact_name, build_forecaster, load_forecaster

logger = logging.getLogger("agentweather.train")

NAIVE_NAME = "naive_persistence_24h"


# --------------------------------------------------------------------------- promotion rule
def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def decide_promotion(
    challenger_rmse: float,
    naive_rmse: float,
    champion_rmse: Optional[float] = None,
) -> tuple:
    """(promote?, reason). The challenger must be strictly better than the naive baseline
    and than the current champion (when there is one)."""
    if not _finite(challenger_rmse):
        return False, "challenger RMSE is not finite"
    if _finite(naive_rmse) and not float(challenger_rmse) < float(naive_rmse):
        return False, f"does not beat the naive baseline ({challenger_rmse:.4f} >= {naive_rmse:.4f})"
    if champion_rmse is not None and _finite(champion_rmse) and not float(challenger_rmse) < float(champion_rmse) * (1.0 - PROMOTION_MARGIN):
        return False, f"does not beat the current champion ({challenger_rmse:.4f} >= {champion_rmse:.4f})"
    if champion_rmse is None or not _finite(champion_rmse):
        return True, f"beats naive ({challenger_rmse:.4f} < {naive_rmse:.4f}); no current champion"
    return True, f"beats naive ({naive_rmse:.4f}) and champion ({champion_rmse:.4f}) with {challenger_rmse:.4f}"


# --------------------------------------------------------------------------- evaluation
def evaluate_family(
    family: str,
    spec: TargetSpec,
    split: Split,
    frame: pd.DataFrame,
    features: list,
    out_dir: Path,
) -> dict:
    """Fit one family on the training rows and score it on the validation rows."""
    started = time.time()
    model = build_forecaster(family)
    try:
        model.fit(split.train, spec, features)
        raw = model.predict(split.val, frame)
        pred = finalise_predictions(spec, raw)
        metrics = regression_metrics(truth_in_units(spec, split.val), pred, circular=spec.circular)
        if not _finite(metrics["rmse"]):
            raise RuntimeError("model produced non-finite predictions")
        path = model.save(out_dir / artifact_name(spec.name, family))
        return {"family": family, "status": "ok", "metrics": metrics, "pred": pred, "artifact": path,
                "seconds": round(time.time() - started, 1), "error": None}
    except Exception as exc:  # one failing family must not stop the others
        logger.exception("%s failed for %s", family, spec.name)
        return {"family": family, "status": "failed", "metrics": None, "pred": None, "artifact": None,
                "seconds": round(time.time() - started, 1), "error": f"{type(exc).__name__}: {exc}"}


def champion_rmse_now(storage, spec: TargetSpec, split: Split, frame: pd.DataFrame) -> Optional[float]:
    """Re-score the current champion on THIS validation window so the comparison is fair."""
    if storage is None:
        return None
    try:
        champion = storage.get_champion(spec.name)
        if champion is None:
            return None
        path = storage.load_champion_artifact(spec.name)
        if path is None:
            return None
        model = load_forecaster(Path(path), champion.get("model_family"))
        pred = finalise_predictions(spec, model.predict(split.val, frame))
        score = regression_metrics(truth_in_units(spec, split.val), pred, circular=spec.circular)["rmse"]
        return float(score) if _finite(score) else None
    except Exception as exc:
        logger.warning("could not re-score the champion for %s (%s); treating as no champion", spec.name, exc)
        return None


# --------------------------------------------------------------------------- pipeline
def run_training(
    storage=None,
    frame: Optional[pd.DataFrame] = None,
    metrics: Optional[list] = None,
    families: Optional[list] = None,
    val_days: int = common.VAL_DAYS,
    gap_hours: int = common.GAP_HOURS,
    report_dir: Path = REPORT_DIR,
    register: bool = True,
) -> dict:
    frame = load_frame(storage) if frame is None else frame
    split = chronological_split(frame, val_days=val_days, gap_hours=gap_hours)
    features = feature_columns(frame)
    metrics = metrics or list(config.RAW_METRICS)
    families = families or list(FAMILIES)
    logger.info("split: train %s .. %s (%d rows) | val %s .. %s (%d rows)", split.info["train_start"],
                split.info["train_end"], split.info["n_train"], split.info["val_start"], split.info["val_end"],
                split.info["n_val"])

    rows, decisions, predictions = [], [], []
    with tempfile.TemporaryDirectory(prefix="aw_candidates_") as tmp:
        tmp_dir = Path(tmp)
        for metric in metrics:
            spec = TARGET_SPECS[metric]
            truth = truth_in_units(spec, split.val)
            naive_pred = naive_baseline(spec, split.val)
            naive = regression_metrics(truth, naive_pred, circular=spec.circular)
            rows.append(_row(metric, NAIVE_NAME, "baseline", naive, split, naive, "ok", 0.0, None))

            results = [evaluate_family(f, spec, split, frame, features, tmp_dir) for f in families]
            ok = [r for r in results if r["status"] == "ok"]
            for r in results:
                rows.append(_row(metric, r["family"], "model", r["metrics"], split, naive, r["status"], r["seconds"], r["error"]))

            decision = {"metric": metric, "naive_rmse": naive["rmse"], "best_model": None, "best_rmse": None,
                        "champion_rmse_now": None, "promoted": False, "reason": "", "version": None,
                        "serving": "naive_baseline"}
            if not ok:
                decision["reason"] = "every model family failed"
            else:
                best = min(ok, key=lambda r: r["metrics"]["rmse"])
                decision["best_model"], decision["best_rmse"] = best["family"], best["metrics"]["rmse"]
                champ = champion_rmse_now(storage if register else None, spec, split, frame)
                decision["champion_rmse_now"] = champ
                promote, reason = decide_promotion(best["metrics"]["rmse"], naive["rmse"], champ)
                decision["reason"] = reason
                if promote and register and storage is not None:
                    outcome = storage.register_model(
                        metric=metric,
                        model_family=best["family"],
                        artifact_path=best["artifact"],
                        val_rmse=best["metrics"]["rmse"],
                        val_mae=best["metrics"]["mae"],
                        val_r2=best["metrics"]["r2"],
                        train_start=split.info["train_start"],
                        train_end=split.info["train_end"],
                        extra={"val_start": split.info["val_start"], "val_end": split.info["val_end"],
                               "naive_rmse": naive["rmse"], "gap_hours": split.info["gap_hours"],
                               "features": len(features)},
                        champion_rmse=champ,
                    )
                    decision["promoted"] = bool(outcome["promoted"])
                    decision["version"] = outcome["version"]
                    decision["reason"] = f"{reason}; registry: {outcome['reason']}"
                elif promote:
                    decision["reason"] = f"{reason} (registry skipped)"
                    decision["promoted"] = False
                if decision["promoted"] or (champ is not None):
                    decision["serving"] = "champion"
                predictions.append(_prediction_frame(split, metric, truth, naive_pred, best))
            decisions.append(decision)

    benchmarks = pd.DataFrame(rows)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    benchmarks.to_csv(report_dir / "model_benchmarks.csv", index=False)
    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "city": config.CITY,
        "split": split.info,
        "features_used": len(features),
        "benchmarks": benchmarks.to_dict(orient="records"),
        "decisions": decisions,
    }
    write_json(report_dir / "model_benchmarks.json", summary)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(report_dir / "validation_predictions.csv", index=False)
    try:
        _plot_skill(benchmarks, Path(report_dir) / "figures" / "model_comparison.png")
    except Exception as exc:  # a plotting problem must never fail training
        logger.warning("could not draw the comparison chart: %s", exc)
    return summary


def _row(metric, name, kind, metrics, split, naive, status, seconds, error) -> dict:
    metrics = metrics or {"rmse": np.nan, "mae": np.nan, "r2": np.nan}
    improvement = np.nan
    if _finite(naive["rmse"]) and naive["rmse"] > 0 and _finite(metrics["rmse"]):
        improvement = 100.0 * (1.0 - metrics["rmse"] / naive["rmse"])
    return {
        "metric": metric,
        "model": name,
        "kind": kind,
        "val_rmse": metrics["rmse"],
        "val_mae": metrics["mae"],
        "val_r2": metrics["r2"],
        "rmse_improvement_vs_naive_pct": improvement,
        "beats_naive": bool(kind == "model" and status == "ok" and _finite(metrics["rmse"]) and metrics["rmse"] < naive["rmse"]),
        "train_start": split.info["train_start"],
        "train_end": split.info["train_end"],
        "val_start": split.info["val_start"],
        "val_end": split.info["val_end"],
        "status": status,
        "fit_seconds": seconds,
        "error": error,
    }


def _prediction_frame(split: Split, metric: str, truth, naive_pred, best: dict) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": split.val["timestamp"].to_numpy(),
        "metric": metric,
        "actual_24h_ahead": truth,
        "naive": naive_pred,
        "best_model": best["family"],
        "best_prediction": best["pred"],
    })


FAMILY_STYLE = {
    "statistical_sarimax": ("#257de0", "Statistical (SARIMAX)"),
    "classical_random_forest": ("#f47230", "Classical ML (Random Forest)"),
    "deep_pytorch_mlp": ("#00b894", "Deep learning (PyTorch MLP)"),
}
METRIC_LABELS = {
    "aqi": "AQI", "temperature_c": "Temperature", "precipitation_mm": "Precipitation",
    "rain_probability_pct": "Rain probability", "humidity_pct": "Humidity", "uv_index": "UV index",
    "wind_speed": "Wind speed", "wind_direction": "Wind direction",
}


def _plot_skill(benchmarks: pd.DataFrame, path: Path) -> None:
    """Grouped bars: RMSE improvement of every model family over the 24h naive baseline.
    Uses the same palette as the EDA figures; negative bars (worse than naive) are kept."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = benchmarks[benchmarks["kind"] == "model"]
    if models.empty:
        return
    table = models.pivot(index="metric", columns="model", values="rmse_improvement_vs_naive_pct")
    metrics = [m for m in METRIC_LABELS if m in table.index] + [m for m in table.index if m not in METRIC_LABELS]
    families = [f for f in FAMILY_STYLE if f in table.columns] + [f for f in table.columns if f not in FAMILY_STYLE]
    table = table.loc[metrics, families]

    ink, muted, grid = "#191919", "#666666", "#e6e6e6"
    fig, ax = plt.subplots(figsize=(11, 5.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    width = 0.8 / max(1, len(families))
    x = np.arange(len(metrics))
    for i, family in enumerate(families):
        colour, label = FAMILY_STYLE.get(family, ("#999999", family))
        values = table[family].to_numpy(dtype=float)
        ax.bar(x + (i - (len(families) - 1) / 2) * width, values, width * 0.92, color=colour, label=label,
               edgecolor="white", linewidth=1.5, zorder=3)
    # label only the best family of each metric, so the winner reads at a glance
    best = table.max(axis=1)
    for j, metric in enumerate(metrics):
        if np.isfinite(best[metric]):
            i = int(np.nanargmax(table.loc[metric].to_numpy(dtype=float)))
            bar_x = j + (i - (len(families) - 1) / 2) * width
            ax.annotate(f"{best[metric]:.1f}%", (bar_x, best[metric]), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, color=ink, fontweight="semibold")
    ax.axhline(0, color=ink, linewidth=1.0, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics], fontsize=9.5, color=ink)
    ax.set_ylabel("RMSE improvement over the 24h naive baseline (%)", fontsize=10, color=muted)
    ax.set_title("Validation skill of each model family (higher is better)", loc="left", fontsize=13,
                 color=ink, fontweight="semibold", pad=14)
    ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(axis="both", length=0, colors=muted)
    ax.margins(y=0.12)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(families))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AgentWeather: train, benchmark and register models")
    parser.add_argument("--metrics", default="", help="comma-separated subset of metrics (default: all 8)")
    parser.add_argument("--families", default="", help="comma-separated subset of: " + ", ".join(FAMILIES))
    parser.add_argument("--val-days", type=int, default=common.VAL_DAYS)
    parser.add_argument("--gap-hours", type=int, default=common.GAP_HOURS)
    parser.add_argument("--local-only", action="store_true", help="skip Hopsworks, use the local registry")
    parser.add_argument("--no-register", action="store_true", help="benchmark only, do not touch the registry")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] or None
    families = [f.strip() for f in args.families.split(",") if f.strip()] or None
    for name in (metrics or []):
        if name not in TARGET_SPECS:
            raise SystemExit(f"unknown metric '{name}'. choose from: {', '.join(TARGET_SPECS)}")
    for name in (families or []):
        if name not in FAMILIES:
            raise SystemExit(f"unknown family '{name}'. choose from: {', '.join(FAMILIES)}")
    from src.utils.storage import Storage

    storage = Storage(force_local=True if args.local_only else None)
    summary = run_training(storage=storage, metrics=metrics, families=families, val_days=args.val_days,
                           gap_hours=args.gap_hours, register=not args.no_register)
    print("\nSplit:", summary["split"]["train_start"], "->", summary["split"]["train_end"], "| validation",
          summary["split"]["val_start"], "->", summary["split"]["val_end"])
    bench = pd.DataFrame(summary["benchmarks"])
    show = bench[["metric", "model", "val_rmse", "val_mae", "val_r2", "rmse_improvement_vs_naive_pct", "status"]]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(show.to_string(index=False))
    print("\nDecisions:")
    for d in summary["decisions"]:
        flag = "PROMOTED" if d["promoted"] else "kept previous / naive"
        print(f"  {d['metric']:<22} {flag:<22} best={d['best_model']}  {d['reason']}")
    print("\nSaved report/model_benchmarks.csv and .json")
    print("Storage:", storage.status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
