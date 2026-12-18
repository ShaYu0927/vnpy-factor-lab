"""Load a frozen synergistic pool and connect it to the event replay runtime."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, time, timezone
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.alpha.mining.mining_workflow import _write_json
from vnpy.config.config_workflow_options import (
    PoolReplayConfig,
    parse_factor_pool_config as parse_factor_pool_config,
    validate_pool_replay,
)

if TYPE_CHECKING:
    from vnpy.config.config_runtime_config import RuntimeConfig


def run_pool_replay(runtime: RuntimeConfig, options: PoolReplayConfig, *, replay: Callable[..., dict]) -> dict:
    """
    @brief 加载冻结因子池并运行事件驱动的历史回放。

    @param runtime (RuntimeConfig)
    @param options (PoolReplayConfig)
    @param replay (Callable[..., dict])
    """
    settings = runtime.options
    if settings.factor_pool != options:
        validate_pool_replay(runtime.raw, runtime.parquet)
    pool = FrozenAlphaPool.load(options.path)
    definitions = pool.merge_definitions(tuple(Alpha(**item) for item in settings.alphas))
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
