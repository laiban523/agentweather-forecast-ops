"""The three required model families, behind one small interface.

    statistical   SARIMAX (24h seasonal cycle)           -> SarimaxForecaster
    classical ML  Random Forest on engineered features   -> RandomForestForecaster
    deep learning PyTorch multi-layer MLP (CPU)          -> TorchMLPForecaster

Every forecaster is trained on ONE target (wind direction has two outputs, sin and cos)
and can be saved to / loaded from a single file, so the model registry only ever sees
plain files.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from src import config
from src.training.common import SEED, FeatureScaler, TargetSpec, target_matrix

HORIZON = config.HORIZON_HOURS

FAMILY_STATISTICAL = "statistical_sarimax"
FAMILY_CLASSICAL = "classical_random_forest"
FAMILY_DEEP = "deep_pytorch_mlp"
FAMILIES = (FAMILY_STATISTICAL, FAMILY_CLASSICAL, FAMILY_DEEP)


# --------------------------------------------------------------------------- SARIMAX
SARIMAX_ORDER = (2, 0, 1)
SARIMAX_SEASONAL = (1, 0, 0, 24)
SARIMAX_MAX_TRAIN_HOURS = 24 * 240


def hourly_series(frame: pd.DataFrame, column: str) -> pd.Series:
    """Contiguous hourly series of one column (short gaps interpolated)."""
    series = frame.set_index("timestamp")[column].astype(float).sort_index()
    series = series[~series.index.duplicated(keep="last")]
    return series.asfreq("h").interpolate(limit_direction="both")


LEVEL_WINDOW_H = 24 * 7


def causal_level(series: pd.Series) -> pd.Series:
    """Trailing 7-day mean using only past and present values (so it can never leak the future).
    SARIMAX models the deviation from this slowly moving level, which lets it follow the
    seasons instead of being pulled back to one fixed training average."""
    level = series.rolling(LEVEL_WINDOW_H, min_periods=24).mean()
    return level.bfill().ffill()


def _sarimax_model(series: pd.Series):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    return SARIMAX(
        series,
        order=SARIMAX_ORDER,
        seasonal_order=SARIMAX_SEASONAL,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )


class SarimaxForecaster:
    """Seasonal ARIMA on the target's own history.

    The model works on the deviation from a trailing 7-day level. Parameters are estimated
    on training rows only. At prediction time the fixed
    parameters are used to *filter* the observed history, which gives the exact 24h-ahead
    forecast from every origin hour (Z * T^24 * filtered state) without ever refitting
    on validation data.
    """

    family = FAMILY_STATISTICAL

    def __init__(self) -> None:
        self.columns: list = []
        self.params: list = []
        self.trained_through: Optional[str] = None

    @staticmethod
    def _source_columns(spec: TargetSpec) -> list:
        # the metric's own current value; wind direction is modelled through sin/cos
        return ["wind_dir_sin", "wind_dir_cos"] if spec.circular else [spec.name]

    def fit(self, train: pd.DataFrame, spec: TargetSpec, features=None) -> "SarimaxForecaster":
        self.columns = self._source_columns(spec)
        self.params = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for column in self.columns:
                series = hourly_series(train, column)
                deviation = (series - causal_level(series)).iloc[-SARIMAX_MAX_TRAIN_HOURS:]
                result = _sarimax_model(deviation).fit(disp=False, maxiter=80, method="lbfgs")
                self.params.append(np.asarray(result.params, dtype=float))
        self.trained_through = train["timestamp"].max().isoformat()
        return self

    def predict(self, frame: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
        """24h-ahead forecast issued at each timestamp in `frame`, using `history` up to that time."""
        outputs = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for column, params in zip(self.columns, self.params):
                series = hourly_series(history, column)
                level = causal_level(series)
                filtered = _sarimax_model(series - level).filter(params).filter_results
                if np.abs(filtered.obs_intercept).max() > 0 or np.abs(filtered.state_intercept).max() > 0:
                    raise RuntimeError("SARIMAX has intercept terms; fast 24h forecast is not valid")
                design = filtered.design[:, :, -1]
                transition = filtered.transition[:, :, -1]
                reach = design @ np.linalg.matrix_power(transition, HORIZON)
                forecast = (reach @ filtered.filtered_state).ravel() + level.to_numpy()
                outputs.append(pd.Series(forecast, index=series.index).reindex(frame["timestamp"]).to_numpy())
        return np.column_stack(outputs)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "family": self.family,
                "columns": self.columns,
                "params": [p.tolist() for p in self.params],
                "level_window_hours": LEVEL_WINDOW_H,
                "order": SARIMAX_ORDER,
                "seasonal_order": SARIMAX_SEASONAL,
                "trained_through": self.trained_through,
            },
            path,
            compress=3,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "SarimaxForecaster":
        blob = joblib.load(path)
        model = cls()
        model.columns = blob["columns"]
        model.params = [np.asarray(p, dtype=float) for p in blob["params"]]
        model.trained_through = blob.get("trained_through")
        return model


# --------------------------------------------------------------------------- Random Forest
class RandomForestForecaster:
    family = FAMILY_CLASSICAL

    def __init__(self, n_estimators: int = 120, max_depth: int = 12, min_samples_leaf: int = 5) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.model = None
        self.features: list = []

    def fit(self, train: pd.DataFrame, spec: TargetSpec, features: list) -> "RandomForestForecaster":
        from sklearn.ensemble import RandomForestRegressor

        self.features = list(features)
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=0.5,
            n_jobs=-1,
            random_state=SEED,
        )
        y = target_matrix(spec, train)
        self.model.fit(train[self.features].to_numpy(dtype=float), y if y.shape[1] > 1 else y.ravel())
        return self

    def predict(self, frame: pd.DataFrame, history: Optional[pd.DataFrame] = None) -> np.ndarray:
        raw = self.model.predict(frame[self.features].to_numpy(dtype=float))
        return raw.reshape(len(frame), -1)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"family": self.family, "features": self.features, "model": self.model}, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path) -> "RandomForestForecaster":
        blob = joblib.load(path)
        model = cls()
        model.features = blob["features"]
        model.model = blob["model"]
        return model


# --------------------------------------------------------------------------- PyTorch MLP
def _build_net(n_in: int, n_out: int, hidden: tuple, dropout: float):
    import torch.nn as nn

    layers: list = []
    width = n_in
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
        width = size
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class TorchMLPForecaster:
    """Multi-layer perceptron (input -> 128 -> 64 -> 32 -> output), CPU only.

    * inputs are standardised with a scaler fitted on the training rows only;
    * non-circular targets are standardised with the training mean/std;
    * early stopping watches the NEWEST 15% of the training rows (chronological),
      never the held-out validation window.
    """

    family = FAMILY_DEEP
    HIDDEN = (128, 64, 32)

    def __init__(self, epochs: int = 80, batch_size: int = 256, lr: float = 2e-3, patience: int = 10) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.net = None
        self.scaler: Optional[FeatureScaler] = None
        self.y_mean: Optional[np.ndarray] = None
        self.y_std: Optional[np.ndarray] = None
        self.features: list = []
        self.n_out = 1
        self.history: dict = {}

    def fit(self, train: pd.DataFrame, spec: TargetSpec, features: list) -> "TorchMLPForecaster":
        import torch

        torch.manual_seed(SEED)
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        self.features = list(features)
        self.n_out = spec.n_outputs
        self.scaler = FeatureScaler().fit(train, self.features)
        x_all = self.scaler.transform(train)
        y_all = target_matrix(spec, train)
        if spec.circular:                      # sin/cos already live in [-1, 1]
            self.y_mean, self.y_std = np.zeros(self.n_out), np.ones(self.n_out)
        else:
            self.y_mean = y_all.mean(axis=0)
            std = y_all.std(axis=0)
            self.y_std = np.where(std < 1e-9, 1.0, std)
        y_all = (y_all - self.y_mean) / self.y_std

        split = int(len(x_all) * 0.85)         # chronological inner split of the TRAINING rows
        x_fit, y_fit = torch.tensor(x_all[:split], dtype=torch.float32), torch.tensor(y_all[:split], dtype=torch.float32)
        x_inner, y_inner = torch.tensor(x_all[split:], dtype=torch.float32), torch.tensor(y_all[split:], dtype=torch.float32)

        self.net = _build_net(x_all.shape[1], self.n_out, self.HIDDEN, dropout=0.1)
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = torch.nn.MSELoss()
        generator = torch.Generator().manual_seed(SEED)
        best_loss, best_state, stale = float("inf"), None, 0
        losses = []
        for epoch in range(self.epochs):
            self.net.train()
            order = torch.randperm(len(x_fit), generator=generator)     # shuffles minibatches inside TRAIN only
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(self.net(x_fit[idx]), y_fit[idx])
                loss.backward()
                optimiser.step()
            self.net.eval()
            with torch.no_grad():
                inner = float(loss_fn(self.net(x_inner), y_inner))
            losses.append(inner)
            if inner < best_loss - 1e-6:
                best_loss, stale = inner, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        self.history = {"epochs_run": len(losses), "best_inner_mse": best_loss}
        return self

    def predict(self, frame: pd.DataFrame, history: Optional[pd.DataFrame] = None) -> np.ndarray:
        import torch

        x = torch.tensor(self.scaler.transform(frame), dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            out = self.net(x).numpy()
        return out * self.y_std + self.y_mean

    def save(self, path: Path) -> Path:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "family": self.family,
                "state_dict": self.net.state_dict(),
                "scaler": self.scaler.state(),
                "y_mean": self.y_mean.tolist(),
                "y_std": self.y_std.tolist(),
                "features": self.features,
                "n_out": self.n_out,
                "hidden": list(self.HIDDEN),
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "TorchMLPForecaster":
        import torch

        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = cls()
        model.features = list(blob["features"])
        model.n_out = int(blob["n_out"])
        model.scaler = FeatureScaler.from_state(blob["scaler"])
        model.y_mean = np.asarray(blob["y_mean"], dtype=float)
        model.y_std = np.asarray(blob["y_std"], dtype=float)
        model.net = _build_net(len(model.features), model.n_out, tuple(blob["hidden"]), dropout=0.1)
        model.net.load_state_dict(blob["state_dict"])
        model.net.eval()
        return model


# --------------------------------------------------------------------------- dispatch
_LOADERS = {
    FAMILY_STATISTICAL: SarimaxForecaster,
    FAMILY_CLASSICAL: RandomForestForecaster,
    FAMILY_DEEP: TorchMLPForecaster,
}


def build_forecaster(family: str):
    if family not in _LOADERS:
        raise ValueError(f"unknown model family: {family}")
    return _LOADERS[family]()


def artifact_name(metric: str, family: str) -> str:
    return f"{metric}__{family}.{'pt' if family == FAMILY_DEEP else 'joblib'}"


def load_forecaster(path: Path, family: Optional[str] = None):
    """Load a saved model of any family. The family is read from the file name when not given."""
    path = Path(path)
    if family is None:
        for candidate in FAMILIES:
            if candidate in path.name:
                family = candidate
                break
    if family is None:
        raise ValueError(f"cannot tell the model family of {path.name}")
    return _LOADERS[family].load(path)
