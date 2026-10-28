"""Load a frozen synergistic pool and connect it to the event replay runtime."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, time, timezone
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.alpha.mining.mining_workflow import _write_json

if TYPE_CHECKING:
    from vnpy.config.config_runtime_config import ParquetConfig, RuntimeConfig


@dataclass(frozen=True)
class PoolReplayConfig:
    path: Path
    name: str
    output_root: Path


def parse_factor_pool_config(raw: object, config_dir: Path) -> PoolReplayConfig | None:
    if not isinstance(raw, dict):
        raise ValueError("factor_pool must be an object")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("factor_pool.enabled must be a boolean")
    if not enabled:
        return None
    if set(raw) - {"enabled", "path", "name", "output_root"}:
        raise ValueError("unknown factor_pool option")
    path = raw.get("path")
    name = raw.get("name", "synergy_score")
    root = raw.get("output_root", "../data/alpha_pool_replay")
    for key, value in (("path", path), ("output_root", root)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"factor_pool.{key} must be a nonempty path")
    if not isinstance(name, str) or not name.isidentifier() or name in {"datetime", "vt_symbol"}:
        raise ValueError("factor_pool.name must be an identifier that does not shadow index columns")

    def resolve(value: str) -> Path:
        target = Path(value).expanduser()
        return (target if target.is_absolute() else config_dir / target).resolve()

    return PoolReplayConfig(resolve(path), name, resolve(root))


def validate_pool_replay(raw: dict, setting: ParquetConfig) -> None:
    for branch in ("genetic_search", "expression_iteration", "history_batch", "parquet_import", "factor_evaluation"):
        if raw.get(branch, {}).get("enabled", False):
            raise ValueError(f"factor_pool requires frozen replay; disable {branch}.enabled")
    if setting.frequency != "1d":
        raise ValueError("factor_pool requires daily bars")
    if not setting.symbols or not setting.symbols.strip():
        raise ValueError("factor_pool requires an explicit parquet.symbols universe")


def run_pool_replay(runtime: RuntimeConfig, options: PoolReplayConfig, *, replay: Callable[..., dict]) -> dict:
    validate_pool_replay(runtime.raw, runtime.parquet)
    pool = FrozenAlphaPool.load(options.path)
    definitions = pool.merge_definitions(tuple(Alpha(**item) for item in runtime.raw.get("alphas", [])))
    engine = AlphaEngine(definitions)
    if options.name in {item.name for item in engine.definitions}:
        raise ValueError("factor_pool.name conflicts with a registered factor")
    universe = tuple(dict.fromkeys(item.strip() for item in runtime.parquet.symbols.split(",") if item.strip()))
    if len(universe) < pool.min_assets:
        raise ValueError("factor_pool universe has fewer stocks than min_assets")
    options.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(
        prefix=datetime.now(timezone.utc).strftime("pool_replay_%Y%m%dT%H%M%SZ_"), dir=options.output_root,
    ))
    (output / "pool.snapshot.json").write_bytes(pool.snapshot)
    manifest = {
        "status": "replaying", "mode": "frozen_pool_factor_replay", "pool_source": str(options.path),
        "factor_pool": pool.metadata(options.name), "universe": list(universe), "runtime": runtime.raw,
        "section_policy": "complete explicit universe only; skip whole incomplete or invalid cross section",
    }
    _write_json(output / "manifest.json", manifest)
    try:
        result = replay(
            runtime.parquet, alphas=[{"name": item.name, "formula": item.formula} for item in definitions],
            factor_pool=pool, pool_factor_name=options.name,
            publish_from=datetime.combine(pool.train_end, time.min, ZoneInfo("Asia/Shanghai")),
        )
        if not result["factor_samples"]:
            manifest["replay"] = result
            raise ValueError("no pooled factors published; inspect cross-section diagnostics and training boundary")
        response = {"factor_pool": {**pool.metadata(options.name), "output": str(output)}, "replay": result}
        manifest.update(status="complete", result=response)
        return response
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json(output / "manifest.json", manifest)
