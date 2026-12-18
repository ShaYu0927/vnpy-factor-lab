"""Read a complete market interval and calculate all configured formulas once."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from time import perf_counter

from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.alpha.alpha_time_split import build_session_split
from vnpy.config.config_workflow_options import (
    HistoryBatchConfig as HistoryBatchConfig,
    parse_history_batch_config as parse_history_batch_config,
)
from vnpy.datafeed.datafeed_data_market_module import load_market_snapshot


def run_history_batch(runtime, options, engine, definitions, *, module_engine, evaluation=None,
                      on_factors_ready=None, pool: FrozenAlphaPool | None = None) -> dict:
    """
    @brief 复用行情快照，在内存中计算因子并交给评价和训练模块。

    @param runtime (RuntimeConfig)
    @param options (HistoryBatchConfig)
    @param engine (AlphaEngine)
    @param definitions (Sequence[dict])
    @param module_engine (ModuleEngine)
    @param evaluation (FactorEvaluationConfig | None)
    @param on_factors_ready (Callable[[pl.DataFrame, pl.DataFrame, Path], Mapping[str, Any]] | None)
    @param pool (FrozenAlphaPool | None)
    """
    started = perf_counter()
    setting = runtime.parquet
    loaded = load_market_snapshot(module_engine, setting)
    market = loaded.snapshot.frame
    read_seconds = perf_counter() - started

    calculation_started = perf_counter()
    factors = engine.calculate_parallel(market, workers=options.workers)
    if pool is not None:
        factors = pool.filter_warmup(factors, market)
    calculate_seconds = perf_counter() - calculation_started

    root = Path(options.output_root)
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("batch_%Y%m%dT%H%M%SZ_"), dir=root))
    summary = {
        "rows": market.height, "symbols": market["vt_symbol"].n_unique(),
        "dates": market["datetime"].n_unique(), "factors": len(engine.definitions),
        "first": market["datetime"].min().isoformat(), "last": market["datetime"].max().isoformat(),
        "read_seconds": round(read_seconds, 6), "calculate_seconds": round(calculate_seconds, 6),
        "market_snapshot_id": loaded.snapshot.snapshot_id, "market_reused": loaded.reused,
        "market_load_seconds": round(loaded.snapshot.load_seconds, 6),
        "output": str(output),
    }
    manifest = {"runtime": runtime.raw, "alphas": definitions}
    try:
        if pool is not None:
            snapshot = output / "pool.snapshot.json"
            snapshot.write_bytes(pool.snapshot)
            summary["factor_pool"] = {
                "snapshot": str(snapshot), "sha256": pool.identifier,
                "train_end_exclusive": pool.train_end_exclusive, "warmup_bars": pool.warmup_bars,
            }
        if evaluation is not None:
            from vnpy.alpha.modeling.modeling_runtime_evaluation import evaluate_frames

            split = build_session_split(market["datetime"].to_list(), runtime.time_split)
            evaluation = replace(evaluation, train_fraction=runtime.time_split.train_fraction)
            summary["evaluation"] = evaluate_frames(
                market, factors, definitions, evaluation,
                split=split,
                context={"runtime": runtime.raw, "input": asdict(setting),
                         "factor_source": "history batch result reused without rereading or recalculating"},
            )
        if on_factors_ready is not None:
            summary.update(on_factors_ready(factors, market, output))
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["elapsed_seconds"] = round(perf_counter() - started, 6)
        (output / "manifest.json").write_text(
            json.dumps({**manifest, **summary}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    return summary
