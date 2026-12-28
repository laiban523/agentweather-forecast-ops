"""Unified Feature Store + Model Registry wrapper.

Primary backend: Hopsworks (free tier).
Fallback backend: local Parquet (features), SQLite (logs) and ``models/`` (registry).

Behaviour
---------
* Local storage is ALWAYS written (it is a mirror), Hopsworks is written on top of
  it while it works. The pipeline therefore never halts when Hopsworks is down,
  over quota (free-tier compute frozen), rate limited or unreachable.
* The first Hopsworks failure trips a circuit breaker for the rest of the process,
  so a dead backend costs one timeout, not one per call. ``fallback_events``
  records what happened and why.
* Reads merge Hopsworks rows with local rows (local wins on duplicates). This also
  covers Hopsworks' asynchronous materialization (a read right after an insert may
  not see the new rows yet).
* ``sync_to_hopsworks()`` pushes the local backlog once Hopsworks works again
  (e.g. after the monthly free-tier reset).
* Models: every candidate is recorded locally with a metadata JSON. A challenger
  becomes champion only if its validation RMSE is strictly lower than the current
  champion. Only promoted models are pushed to the Hopsworks Model Registry, to
  conserve free-tier quota.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import shutil
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from src import config

logger = logging.getLogger(__name__)

# A challenger must beat the champion by more than floating-point noise (relative), so an
# identical retrained model never replaces the champion and bloats the registry.
PROMOTION_MARGIN = 1e-6

FEATURES = "features"
FORECAST_LEDGER = "forecast_ledger"
AGENT_CALL_LOG = "agent_call_log"
DRIFT_LOG = "drift_log"
FEATURE_GROUP_VERSION = 1
MODEL_NAME_PREFIX = "aw_"


# --------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class FeatureGroupSpec:
    name: str
    primary_key: tuple
    event_time: str
    description: str
    time_columns: tuple = ()
    columns: Optional[dict] = None  # column -> SQLite type; None = free schema (Parquet)


FEATURES_SPEC = FeatureGroupSpec(
    name=FEATURES,
    primary_key=("timestamp",),
    event_time="timestamp",
    description="Hourly fused, imputed, engineered weather/AQI features and 24h-ahead targets (Islamabad)",
    time_columns=("timestamp",),
)

LOG_SPECS = {
    FORECAST_LEDGER: FeatureGroupSpec(
        name=FORECAST_LEDGER,
        primary_key=("forecast_time", "metric"),
        event_time="forecast_time",
        description="Forecast Ledger: every model forecast (issue time, target time, metric, value)",
        time_columns=("forecast_time", "target_time"),
        columns={
            "forecast_time": "TEXT",
            "target_time": "TEXT",
            "metric": "TEXT",
            "forecast": "REAL",
            "model_name": "TEXT",
            "model_version": "TEXT",
        },
    ),
    AGENT_CALL_LOG: FeatureGroupSpec(
        name=AGENT_CALL_LOG,
        primary_key=("call_id",),
        event_time="timestamp",
        description="Agent call log: prompt, response, latency and status of every LLM call (failures included)",
        time_columns=("timestamp",),
        columns={
            "call_id": "TEXT",
            "timestamp": "TEXT",
            "agent": "TEXT",
            "model": "TEXT",
            "prompt": "TEXT",
            "response": "TEXT",
            "latency_ms": "REAL",
            "status": "TEXT",
            "error": "TEXT",
            "alert_quality_score": "REAL",
        },
    ),
    DRIFT_LOG: FeatureGroupSpec(
        name=DRIFT_LOG,
        primary_key=("event_id",),
        event_time="timestamp",
        description="Drift log: time, metric, drift type, score, threshold and action taken",
        time_columns=("timestamp",),
        columns={
            "event_id": "TEXT",
            "timestamp": "TEXT",
            "metric": "TEXT",
            "drift_type": "TEXT",
            "score": "REAL",
            "threshold": "REAL",
            "action_taken": "TEXT",
        },
    ),
}

ALL_SPECS = {FEATURES: FEATURES_SPEC, **LOG_SPECS}


def new_id() -> str:
    """Unique id for call_id / event_id primary keys."""
    return uuid.uuid4().hex


# --------------------------------------------------------------------------- helpers
_QUOTA_HINTS = (
    "quota", "rate limit", "ratelimit", "limit exceeded", "exceeded your", "payment", "insufficient",
    "credit", "billing", "frozen", "suspend", "too many requests",
)
_CONNECTION_HINTS = (
    "connection", "timed out", "timeout", "name resolution", "unreachable", "ssl",
    "max retries", "temporarily unavailable",
)


def classify_error(exc: BaseException) -> str:
    """Bucket a Hopsworks failure as quota_or_rate_limit / connection / other."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    text = f"{type(exc).__name__}: {exc}".lower()
    if status in (402, 403, 429):
        return "quota_or_rate_limit"
    if isinstance(exc, (ConnectionError, TimeoutError)) or any(h in text for h in _CONNECTION_HINTS):
        return "connection"
    if any(h in text for h in _QUOTA_HINTS):
        return "quota_or_rate_limit"
    return "other"


def _utc_iso(value: Any) -> Optional[str]:
    if value is None or value is pd.NaT:
        return None
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.isoformat()


def _sql_value(value: Any) -> Any:
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return _utc_iso(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def _as_utc_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _to_naive_utc(series: pd.Series) -> pd.Series:
    return _to_utc(series).dt.tz_convert(None)


def _empty_features() -> pd.DataFrame:
    return pd.DataFrame({"timestamp": pd.Series([], dtype="datetime64[ns, UTC]")})


def _meta_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number


# --------------------------------------------------------------------------- Hopsworks
class _HopsworksBackend:
    """Thin wrapper around the Hopsworks python client (lazy import)."""

    def __init__(
        self,
        api_key: str,
        project_name: Optional[str],
        host: Optional[str] = None,
    ):
        import hopsworks  # noqa: WPS433 (lazy: package is heavy / may be missing)

        kwargs: dict = {"api_key_value": api_key}
        if project_name:
            kwargs["project"] = project_name
        if host:
            kwargs["host"] = host
            kwargs["port"] = 443
        self.project = hopsworks.login(**kwargs)
        self.fs = self.project.get_feature_store()
        self.mr = self.project.get_model_registry()
        self._groups: dict = {}

    # ---- feature groups
    def _group(self, spec: FeatureGroupSpec):
        if spec.name not in self._groups:
            self._groups[spec.name] = self.fs.get_or_create_feature_group(
                name=spec.name,
                version=FEATURE_GROUP_VERSION,
                primary_key=list(spec.primary_key),
                event_time=spec.event_time,
                description=spec.description,
                online_enabled=False,
                # HUDI works from any OS (DELTA needs a Linux-only client library)
                # and supports the upserts the hourly job relies on.
                time_travel_format="HUDI",
            )
        return self._groups[spec.name]

    def insert(self, spec: FeatureGroupSpec, df: pd.DataFrame) -> None:
        frame = df.copy()
        for col in spec.time_columns:
            if col in frame:
                frame[col] = _to_naive_utc(frame[col])
        # wait_for_job=False: do not block the hourly run on Spark materialization.
        self._group(spec).insert(frame, write_options={"wait_for_job": False})

    def read(self, spec: FeatureGroupSpec) -> pd.DataFrame:
        frame = self._group(spec).read()
        for col in spec.time_columns:
            if col in frame:
                frame[col] = _to_utc(frame[col])
        return frame

    # ---- model registry
    @staticmethod
    def model_name(metric: str) -> str:
        return f"{MODEL_NAME_PREFIX}{metric}"

    def register_model(self, metric: str, artifact_path: Path, meta: dict) -> int:
        metrics = {k: float(meta[k]) for k in ("val_rmse", "val_mae", "val_r2") if _finite(meta.get(k))}
        model = self.mr.python.create_model(
            name=self.model_name(metric),
            metrics=metrics,
            description=json.dumps(meta, default=str),
        )
        model.save(str(artifact_path), keep_original_files=True)
        return int(getattr(model, "version", 0) or 0)

    def best_model(self, metric: str):
        try:
            return self.mr.get_best_model(self.model_name(metric), "val_rmse", "min")
        except Exception as exc:  # "no model registered yet" is not a backend failure
            text = str(exc).lower()
            if any(h in text for h in ("not found", "no model", "could not find", "does not exist")):
                return None
            raise


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# --------------------------------------------------------------------------- Storage
class Storage:
    """Feature Store + Model Registry facade with automatic local fallback."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        models_dir: Optional[Path] = None,
        hopsworks_factory: Optional[Callable[[], Any]] = None,
        force_local: Optional[bool] = None,
        local_data: Optional[bool] = None,
    ):
        self.data_dir = Path(data_dir or config.DATA_DIR)
        self.models_dir = Path(models_dir or config.MODELS_DIR)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.features_path = self.data_dir / "features.parquet"
        self.db_path = self.data_dir / "agentweather.db"
        self.fallback_events: list = []
        self._hops: Any = None
        self._factory = hopsworks_factory or self._default_factory
        self._disabled_reason: Optional[str] = None
        # local_data=True keeps the feature and log TABLES local-only (no Hopsworks reads or writes)
        # while the Model Registry stays on Hopsworks. The hourly CI job runs this way: the repo's
        # parquet/SQLite are the hot copy, and sync_to_hopsworks() pushes one batch every 6 hours
        # instead of one ~3 minute Spark job per write.
        if local_data is None:
            local_data = os.getenv("AW_LOCAL_DATA", "").strip().lower() in ("1", "true", "yes")
        self.local_data = bool(local_data)

        if force_local is None:
            force_local = os.getenv("AW_FORCE_LOCAL", "").strip().lower() in ("1", "true", "yes")
        if force_local:
            self._disabled_reason = "local-only mode (AW_FORCE_LOCAL / --local-only)"
        elif hopsworks_factory is None and not os.getenv("HOPSWORKS_API_KEY"):
            self._disabled_reason = "HOPSWORKS_API_KEY not set"
        self._init_sqlite()

    # ------------------------------------------------------------ backend control
    @staticmethod
    def _default_factory() -> _HopsworksBackend:
        return _HopsworksBackend(
            api_key=os.environ["HOPSWORKS_API_KEY"],
            project_name=os.getenv("HOPSWORKS_PROJECT_NAME") or None,
            host=os.getenv("HOPSWORKS_HOST") or None,
        )

    @property
    def backend(self) -> str:
        """'hopsworks' while the primary backend is usable, else 'local'."""
        return "local" if self._disabled_reason else "hopsworks"

    @property
    def disabled_reason(self) -> Optional[str]:
        return self._disabled_reason

    def status(self) -> dict:
        return {
            "backend": self.backend,
            "disabled_reason": self._disabled_reason,
            "fallback_events": list(self.fallback_events),
        }

    def _disable(self, operation: str, exc: BaseException) -> None:
        category = classify_error(exc)
        self._disabled_reason = f"{category}: {type(exc).__name__}: {exc}"
        self.fallback_events.append(
            {
                "time": datetime.now(timezone.utc).isoformat(),
                "operation": operation,
                "category": category,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        level = logging.ERROR if category == "other" else logging.WARNING
        logger.log(
            level,
            "Hopsworks %s failed (%s). Falling back to local storage for the rest of this run. %s",
            operation, category, exc,
        )

    def _backend(self) -> Optional[Any]:
        if self._disabled_reason:
            return None
        if self._hops is None:
            try:
                self._hops = self._factory()
            except Exception as exc:  # noqa: BLE001 - any failure means "use local"
                self._disable("connect", exc)
                return None
        return self._hops

    def _try_hopsworks(self, operation: str, fn: Callable[[Any], Any]) -> tuple:
        """Run ``fn(backend)``. Returns (result, ok); never raises."""
        backend = self._backend()
        if backend is None:
            return None, False
        try:
            return fn(backend), True
        except Exception as exc:  # noqa: BLE001
            self._disable(operation, exc)
            return None, False

    def _table_op(self, operation: str, fn: Callable[[Any], Any]) -> tuple:
        """Remote feature/log table read or write (skipped in local_data mode)."""
        if self.local_data:
            return None, False
        return self._try_hopsworks(operation, fn)

    # ------------------------------------------------------------ SQLite
    @contextlib.contextmanager
    def _connect(self):
        """SQLite connection that commits on success and is always closed
        (an unclosed handle can lock the database file on Windows)."""
        con = sqlite3.connect(self.db_path)
        try:
            with con:  # commit / rollback
                yield con
        finally:
            con.close()

    def _init_sqlite(self) -> None:
        with self._connect() as con:
            for spec in LOG_SPECS.values():
                cols = ", ".join(f"{c} {t}" for c, t in spec.columns.items())
                pk = ", ".join(spec.primary_key)
                con.execute(f"CREATE TABLE IF NOT EXISTS {spec.name} ({cols}, PRIMARY KEY ({pk}))")
                # Databases created by an earlier version lack newer columns: add them in place.
                have = {row[1] for row in con.execute(f"PRAGMA table_info({spec.name})")}
                for col, sql_type in spec.columns.items():
                    if col not in have:
                        con.execute(f"ALTER TABLE {spec.name} ADD COLUMN {col} {sql_type}")

    # ------------------------------------------------------------ features
    @staticmethod
    def _normalise_features(df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            raise ValueError("features frame needs a 'timestamp' column")
        out = df.copy()
        out["timestamp"] = _to_utc(out["timestamp"])
        out = out.dropna(subset=["timestamp"])
        return out.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)

    def _write_features_local(self, df: pd.DataFrame) -> None:
        existing = self._read_features_local()
        if existing.empty:
            merged = df
        else:
            merged = pd.concat([existing, df], ignore_index=True)
        merged = merged.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
        tmp = self.features_path.with_suffix(".parquet.tmp")
        merged.to_parquet(tmp, index=False)
        os.replace(tmp, self.features_path)

    def _read_features_local(self) -> pd.DataFrame:
        if not self.features_path.exists():
            return _empty_features()
        frame = pd.read_parquet(self.features_path)
        frame["timestamp"] = _to_utc(frame["timestamp"])
        return frame

    def write_features(self, df: pd.DataFrame) -> dict:
        """Upsert hourly feature rows (local always, Hopsworks when available)."""
        if df is None or df.empty:
            return {"rows": 0, "local": False, "hopsworks": False}
        frame = self._normalise_features(df)
        self._write_features_local(frame)
        _, pushed = self._table_op("write_features", lambda b: b.insert(FEATURES_SPEC, frame))
        return {"rows": len(frame), "local": True, "hopsworks": pushed}

    def read_features(
        self,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
    ) -> pd.DataFrame:
        local = self._read_features_local()
        remote, ok = self._table_op("read_features", lambda b: b.read(FEATURES_SPEC))
        if ok and remote is not None and not remote.empty:
            frames = [f for f in (remote, local) if not f.empty]
            merged = pd.concat(frames, ignore_index=True)
            merged = merged.drop_duplicates("timestamp", keep="last")  # local rows come last
        else:
            merged = local
        merged = merged.sort_values("timestamp").reset_index(drop=True) if not merged.empty else merged
        if merged.empty:
            return merged
        if start is not None:
            merged = merged[merged["timestamp"] >= _as_utc_ts(start)]
        if end is not None:
            merged = merged[merged["timestamp"] <= _as_utc_ts(end)]
        return merged.reset_index(drop=True)

    # ------------------------------------------------------------ logs
    @staticmethod
    def _prepare_log(spec: FeatureGroupSpec, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in spec.columns:
            if col not in out.columns:
                out[col] = None
        out = out[list(spec.columns)]
        for col in spec.time_columns:
            out[col] = _to_utc(out[col])
        return out

    def append_log(self, name: str, df: pd.DataFrame) -> dict:
        """Upsert rows into forecast_ledger / agent_call_log / drift_log."""
        if name not in LOG_SPECS:
            raise KeyError(f"unknown log '{name}', expected one of {sorted(LOG_SPECS)}")
        spec = LOG_SPECS[name]
        if df is None or df.empty:
            return {"rows": 0, "local": False, "hopsworks": False}
        frame = self._prepare_log(spec, df)
        cols = list(spec.columns)
        rows = [tuple(_sql_value(v) for v in rec) for rec in frame[cols].itertuples(index=False, name=None)]
        placeholders = ", ".join("?" for _ in cols)
        with self._connect() as con:
            con.executemany(
                f"INSERT OR REPLACE INTO {name} ({', '.join(cols)}) VALUES ({placeholders})", rows
            )
        _, pushed = self._table_op(f"append_log:{name}", lambda b: b.insert(spec, frame))
        return {"rows": len(frame), "local": True, "hopsworks": pushed}

    def _read_log_local(self, spec: FeatureGroupSpec) -> pd.DataFrame:
        with self._connect() as con:
            frame = pd.read_sql_query(f"SELECT * FROM {spec.name} ORDER BY {spec.event_time}", con)
        for col in spec.time_columns:
            frame[col] = _to_utc(frame[col])
        return frame

    def read_log(self, name: str, since: Optional[pd.Timestamp] = None, limit: Optional[int] = None) -> pd.DataFrame:
        if name not in LOG_SPECS:
            raise KeyError(f"unknown log '{name}', expected one of {sorted(LOG_SPECS)}")
        spec = LOG_SPECS[name]
        local = self._read_log_local(spec)
        remote, ok = self._table_op(f"read_log:{name}", lambda b: b.read(spec))
        if ok and remote is not None and not remote.empty:
            merged = pd.concat([remote[list(spec.columns)], local], ignore_index=True)
            merged = merged.drop_duplicates(list(spec.primary_key), keep="last")
        else:
            merged = local
        if not merged.empty:
            merged = merged.sort_values(spec.event_time)
            if since is not None:
                merged = merged[merged[spec.event_time] >= _as_utc_ts(since)]
            if limit:
                merged = merged.tail(int(limit))
        return merged.reset_index(drop=True)

    # ------------------------------------------------------------ sync
    def sync_to_hopsworks(self) -> dict:
        """Push the whole local backlog to Hopsworks (idempotent upserts)."""
        if self._backend() is None:
            return {"synced": False, "reason": self._disabled_reason}
        report: dict = {"synced": True}
        local = self._read_features_local()
        if not local.empty:
            _, ok = self._try_hopsworks("sync:features", lambda b: b.insert(FEATURES_SPEC, local))
            report[FEATURES] = len(local) if ok else "failed"
        for name, spec in LOG_SPECS.items():
            frame = self._read_log_local(spec)
            if frame.empty:
                continue
            _, ok = self._try_hopsworks(f"sync:{name}", lambda b, s=spec, f=frame: b.insert(s, f))
            report[name] = len(frame) if ok else "failed"
        if self._disabled_reason:
            report["synced"] = False
            report["reason"] = self._disabled_reason
        return report

    # ------------------------------------------------------------ model registry
    def _metric_dir(self, metric: str) -> Path:
        return self.models_dir / metric

    def list_models(self, metric: str) -> list:
        """All locally recorded candidates for a metric (metadata dicts), oldest first."""
        out = []
        base = self._metric_dir(metric)
        if not base.exists():
            return out
        for folder in base.glob("v*"):
            meta_file = folder / "metadata.json"
            if meta_file.exists() and folder.name[1:].isdigit():
                meta = json.loads(meta_file.read_text())
                meta["path"] = str(folder / meta["artifact_file"])
                out.append(meta)
        return sorted(out, key=lambda m: m["version"])

    def _local_champion(self, metric: str) -> Optional[dict]:
        champs = [m for m in self.list_models(metric) if m.get("is_champion")]
        return champs[-1] if champs else None

    def get_champion(self, metric: str) -> Optional[dict]:
        """Current champion metadata (best of local and Hopsworks), or None."""
        local = self._local_champion(metric)
        remote_model, ok = self._try_hopsworks(f"get_champion:{metric}", lambda b: b.best_model(metric))
        if ok and remote_model is not None:
            try:
                meta = json.loads(getattr(remote_model, "description", "") or "{}")
            except json.JSONDecodeError:
                meta = {}
            training = getattr(remote_model, "training_metrics", None) or {}
            meta.setdefault("metric", metric)
            meta.setdefault("val_rmse", training.get("val_rmse"))
            meta["source"] = "hopsworks"
            meta["hopsworks_version"] = getattr(remote_model, "version", None)
            meta["is_champion"] = True
            if local is None or _meta_float(meta.get("val_rmse")) < _meta_float(local.get("val_rmse")):
                return meta
        if local is not None:
            local["source"] = "local"
        return local

    def load_champion_artifact(self, metric: str) -> Optional[Path]:
        """Path to the champion's model file (downloads from Hopsworks if needed)."""
        champ = self.get_champion(metric)
        if champ is None:
            return None
        if champ.get("source") == "local":
            return Path(champ["path"])
        model, ok = self._try_hopsworks(f"download:{metric}", lambda b: b.best_model(metric))
        if not ok or model is None:
            local = self._local_champion(metric)
            return Path(local["path"]) if local else None
        folder = Path(model.download())
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        return files[0] if files else None

    def register_model(
        self,
        metric: str,
        model_family: str,
        artifact_path: Path,
        val_rmse: float,
        val_mae: float,
        val_r2: float,
        train_start: Any,
        train_end: Any,
        extra: Optional[dict] = None,
        champion_rmse: Optional[float] = None,
    ) -> dict:
        """Record a candidate model; promote it only if val_rmse beats the champion.

        `champion_rmse` lets the caller pass the champion's RMSE re-measured on the SAME
        validation window as the candidate; without it the stored (older) score is used.

        Returns {"promoted": bool, "reason": str, "version": int, "metadata": dict}.
        """
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(f"model artifact not found: {artifact_path}")
        if not _finite(val_rmse):
            logger.warning("Refusing to register %s/%s: non-finite val_rmse", metric, model_family)
            return {"promoted": False, "reason": "non-finite val_rmse", "version": None, "metadata": {}}

        champion = self.get_champion(metric)
        if champion_rmse is None:
            champion_rmse = _meta_float(champion.get("val_rmse")) if champion else float("nan")
        elif champion is None:
            champion_rmse = float("nan")
        if champion is None:
            promote, reason = True, "first model for this metric"
        elif float(val_rmse) < champion_rmse * (1.0 - PROMOTION_MARGIN):
            promote, reason = True, f"val_rmse {float(val_rmse):.4f} < champion {champion_rmse:.4f}"
        else:
            promote, reason = False, f"val_rmse {float(val_rmse):.4f} >= champion {champion_rmse:.4f}"

        existing = self.list_models(metric)
        version = (existing[-1]["version"] + 1) if existing else 1
        folder = self._metric_dir(metric) / f"v{version}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifact_path, folder / artifact_path.name)

        meta = {
            "metric": metric,
            "model_family": model_family,
            "val_rmse": float(val_rmse),
            "val_mae": float(val_mae),
            "val_r2": float(val_r2),
            "train_start": _utc_iso(train_start),
            "train_end": _utc_iso(train_end),
            "is_champion": promote,
            "version": version,
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "artifact_file": artifact_path.name,
        }
        if extra:
            meta.update(extra)
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

        if promote:
            for old in existing:
                if old.get("is_champion"):
                    old_file = self._metric_dir(metric) / f"v{old['version']}" / "metadata.json"
                    old_meta = json.loads(old_file.read_text())
                    old_meta["is_champion"] = False
                    old_file.write_text(json.dumps(old_meta, indent=2, default=str))
            self._try_hopsworks(
                f"register_model:{metric}",
                lambda b: b.register_model(metric, folder / artifact_path.name, meta),
            )
        logger.info("Model %s/%s v%d promoted=%s (%s)", metric, model_family, version, promote, reason)
        return {"promoted": promote, "reason": reason, "version": version, "metadata": meta}
