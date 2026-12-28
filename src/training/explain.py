"""Explainability for every champion model: SHAP (global + local) and LIME (local).

For each metric the registry champion is loaded and explained on the held-out validation
window; the newest live row (the one that drives the next 24h forecast) is explained locally.

* Random Forest        -> SHAP TreeExplainer (exact)
* PyTorch MLP          -> SHAP KernelExplainer (model-agnostic, small background sample)
* SARIMAX              -> has no feature inputs, so a surrogate Random Forest is fitted to its
                          predictions and explained instead; the surrogate's fidelity (R^2 on
                          held-out rows) is reported next to every SARIMAX explanation.
* Wind direction       -> explained through its two outputs, sin and cos of the angle.

    python -m src.training.explain
    python -m src.training.explain --metrics aqi,uv_index --local-only
"""
from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path
from typing import Callable, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.training import common  # noqa: E402
from src.training.common import TARGET_SPECS, TargetSpec, chronological_split, feature_columns  # noqa: E402
from src.training.eda import BLUE, GRID, INK, LABELS, MUTED, SURFACE, _style  # noqa: E402
from src.training.models import FAMILY_CLASSICAL, FAMILY_DEEP, FAMILY_STATISTICAL, load_forecaster  # noqa: E402

logger = logging.getLogger("agentweather.explain")

EXPLAIN_DIR = common.FIG_DIR / "explainability"
EXPLAIN_JSON = common.REPORT_DIR / "explainability.json"

RAISES, LOWERS = "#c4302f", "#1757ac"     # diverging poles: pushes the forecast up / down
OUTPUT_NAMES = {
    "target_wind_dir_sin": "sin(wind direction)",
    "target_wind_dir_cos": "cos(wind direction)",
}
SURROGATE_ROWS = 2500


# ----------------------------------------------------------------------------- helpers
def feature_group(name: str) -> str:
    """Coarse family of a feature, so the report can say 'lags matter more than the clock'."""
    if "_lag_" in name:
        return "lags (1h, 3h, 24h)"
    if "_roll_" in name:
        return "rolling mean/std (6h, 24h)"
    if name.endswith("_roc_1h"):
        return "1h rate of change"
    if name.startswith(("hour_", "doy_")):
        return "calendar (hour, day of year)"
    if name.startswith("wind_dir_"):
        return "current wind direction"
    return "current observation"


def as_output_array(values) -> np.ndarray:
    """SHAP returns (n, f), (n, f, k) or a list of (n, f); normalise to (n, f, k)."""
    if isinstance(values, list):
        arr = np.stack([np.asarray(v) for v in values], axis=-1)
    else:
        arr = np.asarray(values)
    return arr[..., None] if arr.ndim == 2 else arr


def predict_function(forecaster, family: str, features: list) -> Callable[[np.ndarray], np.ndarray]:
    """Feature matrix (in `features` order) -> raw model outputs (n, k)."""
    if family == FAMILY_CLASSICAL:
        return lambda x: np.asarray(forecaster.model.predict(np.asarray(x, dtype=float))).reshape(len(x), -1)
    if family == FAMILY_DEEP:
        cols = list(forecaster.features)
        return lambda x: forecaster.predict(pd.DataFrame(np.asarray(x, dtype=float), columns=cols))
    raise ValueError(f"no direct predict function for family {family}")


def _even_sample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(frame) <= n:
        return frame
    idx = np.linspace(0, len(frame) - 1, n).round().astype(int)
    return frame.iloc[np.unique(idx)]


def build_surrogate(forecaster, spec: TargetSpec, split, history: pd.DataFrame, features: list):
    """SARIMAX has no feature inputs. Fit a Random Forest on its own predictions (recent
    training rows) and measure how faithfully it mimics SARIMAX on the validation window."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score

    train_part = split.train.iloc[-SURROGATE_ROWS:]
    y_train = forecaster.predict(train_part, history)
    y_val = forecaster.predict(split.val, history)
    rf = RandomForestRegressor(
        n_estimators=120, max_depth=10, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=common.SEED
    )
    rf.fit(train_part[features].to_numpy(dtype=float), y_train if y_train.shape[1] > 1 else y_train.ravel())
    pred = rf.predict(split.val[features].to_numpy(dtype=float)).reshape(len(split.val), -1)
    fidelity = float(np.mean([r2_score(y_val[:, j], pred[:, j]) for j in range(y_val.shape[1])]))
    return rf, fidelity


def shap_values_for(model_fn, family: str, tree_model, x_background, x_explain):
    """Return (values (n, f, k), base_values (k,)) for the explained rows."""
    import shap

    if tree_model is not None:
        explainer = shap.TreeExplainer(tree_model)
        values = as_output_array(explainer.shap_values(x_explain, check_additivity=False))
        base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
    else:
        explainer = shap.KernelExplainer(model_fn, x_background)
        values = as_output_array(explainer.shap_values(x_explain, nsamples=200, silent=True))
        base = np.atleast_1d(np.asarray(explainer.expected_value, dtype=float))
    return values, base


def lime_explain(model_fn, x_train, x_row, features: list, output: int, n_samples: int, n_features: int = 10):
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        x_train, feature_names=features, mode="regression", discretize_continuous=False, random_state=common.SEED
    )
    exp = explainer.explain_instance(
        x_row, lambda x: model_fn(x)[:, output], num_features=n_features, num_samples=n_samples
    )
    return [{"feature": f, "weight": float(w)} for f, w in exp.as_list()]


# ----------------------------------------------------------------------------- figures
def plot_global(importance: pd.Series, title: str, path: Path, top: int = 15) -> str:
    top_imp = importance.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.34 * len(top_imp) + 1.4))
    ax.barh(top_imp.index, top_imp.values, color=BLUE, height=0.62)
    ax.set_xlabel("mean |SHAP value| (effect on the 24h forecast)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_local(panels: list, title: str, path: Path, xlabel: str) -> str:
    """panels = [(subtitle, [(feature, signed value), ...]), ...] drawn side by side."""
    n = len(panels)
    height = max(len(items) for _, items in panels) * 0.36 + 1.6
    fig, axes = plt.subplots(1, n, figsize=(6.4 * n, height), squeeze=False)
    for ax, (subtitle, items) in zip(axes[0], panels):
        items = sorted(items, key=lambda kv: abs(kv[1]))
        names = [k for k, _ in items]
        vals = np.array([v for _, v in items], dtype=float)
        ax.barh(names, vals, color=[RAISES if v >= 0 else LOWERS for v in vals], height=0.62)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_title(subtitle)
        ax.grid(axis="y", visible=False)
        span = float(np.abs(vals).max()) or 1.0
        ax.set_xlim(-span * 1.15, span * 1.15)
    fig.suptitle(title, y=1.02, fontsize=11, color=INK)
    fig.text(0.5, -0.02, "red = pushes the forecast up   |   blue = pushes the forecast down", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return str(path)


# ----------------------------------------------------------------------------- one metric
def explain_metric(
    metric: str,
    forecaster,
    family: str,
    frame: pd.DataFrame,
    split,
    out_dir: Path = EXPLAIN_DIR,
    n_explain: int = 150,
    n_background: int = 50,
    lime_samples: int = 1000,
) -> dict:
    """Explain one champion. Returns a JSON-ready dict and writes four figures."""
    _style()
    spec = TARGET_SPECS[metric]
    features = list(getattr(forecaster, "features", None) or feature_columns(frame))
    out_dir = Path(out_dir)
    outputs = [OUTPUT_NAMES.get(c, LABELS.get(metric, metric)) for c in spec.columns]

    tree_model, surrogate_fidelity = None, None
    if family == FAMILY_CLASSICAL:
        model_fn = predict_function(forecaster, family, features)
        tree_model = forecaster.model
        explained = "Random Forest (SHAP TreeExplainer)"
    elif family == FAMILY_DEEP:
        model_fn = predict_function(forecaster, family, features)
        explained = "PyTorch MLP (SHAP KernelExplainer)"
    elif family == FAMILY_STATISTICAL:
        tree_model, surrogate_fidelity = build_surrogate(forecaster, spec, split, frame, features)
        model_fn = lambda x: np.asarray(tree_model.predict(np.asarray(x, dtype=float))).reshape(len(x), -1)  # noqa: E731
        explained = f"SARIMAX via surrogate Random Forest (fidelity R2 = {surrogate_fidelity:.2f})"
    else:
        raise ValueError(f"unknown model family: {family}")

    # The live row drives the next 24h forecast; fall back to the newest validation row.
    live_pool = split.live if len(split.live) else split.val
    live_row = live_pool.iloc[[-1]]
    sample = _even_sample(split.val, n_explain)
    x_explain = np.vstack([sample[features].to_numpy(dtype=float), live_row[features].to_numpy(dtype=float)])
    background = _even_sample(split.train, n_background)[features].to_numpy(dtype=float)
    lime_train = _even_sample(split.train, 2000)[features].to_numpy(dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values, base = shap_values_for(model_fn, family, tree_model, background, x_explain)
    global_vals, local_vals = values[:-1], values[-1]            # (n, f, k), (f, k)
    importance = pd.Series(np.abs(global_vals).mean(axis=(0, 2)), index=features)

    raw_live = model_fn(x_explain[-1:])
    live_prediction = common.finalise_predictions(spec, raw_live)[0]
    ts = pd.Timestamp(live_row["timestamp"].iloc[0])
    unit = LABELS.get(metric, metric)

    fig_global = plot_global(
        importance, f"{unit}: what drives the 24h forecast ({explained.split(' (')[0]})", out_dir / f"{metric}_shap_global.png"
    )

    local_items = []
    for k in range(local_vals.shape[1]):
        order = np.argsort(-np.abs(local_vals[:, k]))[:10]
        local_items.append([(f"{features[i]} = {x_explain[-1, i]:.2f}", float(local_vals[i, k])) for i in order])
    panels = [(outputs[k], local_items[k]) for k in range(len(outputs))]
    fig_local = plot_local(
        panels,
        f"{unit}: SHAP for the newest hour ({ts:%Y-%m-%d %H:%M} UTC), forecast {np.round(live_prediction, 2)}",
        out_dir / f"{metric}_shap_local.png",
        "SHAP value (model output units)",
    )

    lime_all = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(len(outputs)):
            lime_all.append(lime_explain(model_fn, lime_train, x_explain[-1], features, k, lime_samples))
    fig_lime = plot_local(
        [(outputs[k], [(d["feature"], d["weight"]) for d in lime_all[k]]) for k in range(len(outputs))],
        f"{unit}: LIME for the newest hour ({ts:%Y-%m-%d %H:%M} UTC)",
        out_dir / f"{metric}_lime_local.png",
        "LIME local weight",
    )

    groups = importance.groupby([feature_group(f) for f in importance.index]).sum()
    groups = (groups / groups.sum() * 100).sort_values(ascending=False)
    ranked = importance.sort_values(ascending=False)
    return {
        "metric": metric,
        "model_family": family,
        "explained_model": explained,
        "outputs": outputs,
        "n_features": len(features),
        "n_rows_explained": int(len(global_vals)),
        "surrogate_fidelity_r2": surrogate_fidelity,
        "base_value": [float(b) for b in base],
        "live_row_timestamp": ts.isoformat(),
        "live_forecast": [float(v) for v in np.atleast_1d(live_prediction)],
        "global_top": [{"feature": f, "mean_abs_shap": float(v)} for f, v in ranked.head(15).items()],
        "global_by_group_pct": {k: float(v) for k, v in groups.items()},
        "local_shap_top": {
            outputs[k]: [{"feature": f.split(" = ")[0], "value": float(x_explain[-1, features.index(f.split(" = ")[0])]), "shap": s} for f, s in local_items[k]]
            for k in range(len(outputs))
        },
        "local_lime_top": {outputs[k]: lime_all[k] for k in range(len(outputs))},
        "figures": {"shap_global": fig_global, "shap_local": fig_local, "lime_local": fig_lime},
    }


# ----------------------------------------------------------------------------- driver
def run_explain(
    storage,
    metrics: Optional[list] = None,
    out_dir: Path = EXPLAIN_DIR,
    json_path: Path = EXPLAIN_JSON,
    n_explain: int = 150,
    n_background: int = 50,
    lime_samples: int = 1000,
    val_days: int = common.VAL_DAYS,
) -> dict:
    frame = common.load_frame(storage)
    split = chronological_split(frame, val_days=val_days)
    report = {"split": split.info, "metrics": {}, "skipped": {}}
    for metric in metrics or list(TARGET_SPECS):
        champion = storage.get_champion(metric)
        path = storage.load_champion_artifact(metric) if champion else None
        if champion is None or path is None:
            report["skipped"][metric] = "no champion in the registry (run train first, or the naive baseline is serving)"
            logger.warning("%s: no champion to explain", metric)
            continue
        family = champion.get("model_family")
        try:
            forecaster = load_forecaster(path, family)
            report["metrics"][metric] = explain_metric(
                metric, forecaster, family, frame, split, out_dir, n_explain, n_background, lime_samples
            )
            top = report["metrics"][metric]["global_top"][0]["feature"]
            logger.info("%s (%s): top feature %s", metric, family, top)
        except Exception as exc:  # one metric failing must not stop the other seven
            logger.exception("explanation failed for %s", metric)
            report["skipped"][metric] = f"{type(exc).__name__}: {exc}"
    common.write_json(json_path, report)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SHAP and LIME explanations for the champion models")
    p.add_argument("--metrics", default="", help="comma-separated subset (default: all eight)")
    p.add_argument("--local-only", action="store_true", help="use only the local registry and parquet")
    p.add_argument("--n-explain", type=int, default=150)
    p.add_argument("--n-background", type=int, default=50)
    p.add_argument("--lime-samples", type=int, default=1000)
    p.add_argument("--val-days", type=int, default=common.VAL_DAYS, help="must match the window used by train")
    p.add_argument("--out-dir", default=str(EXPLAIN_DIR))
    p.add_argument("--json", default=str(EXPLAIN_JSON))
    return p


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("shap", "numba", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] or None
    for name in metrics or []:
        if name not in TARGET_SPECS:
            raise SystemExit(f"unknown metric '{name}'. choose from: {', '.join(TARGET_SPECS)}")
    from src.utils.storage import Storage

    storage = Storage(force_local=True if args.local_only else None)
    report = run_explain(
        storage, metrics, Path(args.out_dir), Path(args.json), args.n_explain, args.n_background, args.lime_samples, args.val_days
    )
    done, skipped = report["metrics"], report["skipped"]
    for metric, item in done.items():
        print(f"{metric:<22} {item['model_family']:<26} top feature: {item['global_top'][0]['feature']}")
    for metric, why in skipped.items():
        print(f"{metric:<22} skipped: {why}")
    print(f"explained {len(done)} of {len(done) + len(skipped)} metrics -> {args.out_dir}")
    print(f"json: {args.json}")
    return 0 if done else 1


if __name__ == "__main__":
    raise SystemExit(main())
