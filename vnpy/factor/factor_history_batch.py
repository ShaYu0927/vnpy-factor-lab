"""Read a complete market interval and calculate all configured formulas once."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from time import perf_counter

import polars as pl

from vnpy.datafeed.datafeed_data_market_module import load_market_snapshot
from vnpy.common.common_logger import get_logger
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.expression.expression_tree_format import format_tree
from vnpy.config.config_workflow_options import (
    HistoryBatchConfig as HistoryBatchConfig,
    parse_history_batch_config as parse_history_batch_config,
)


def run_history_batch(runtime, options, engine, definitions, *, module_engine, evaluation=None,
                      on_factors_ready=None) -> dict:
    """Borrow module-owned market data for one formula calculation round."""
    started = perf_counter()
    setting = runtime.parquet
    loaded = load_market_snapshot(module_engine, setting)
    market = loaded.snapshot.frame
    read_seconds = perf_counter() - started
    logger = get_logger("main.factor_flow")
    logger.info("[因子流程] 历史批量计算：固定因子 %d 个；本次不产生遗传搜索子代", len(definitions))
    for definition in definitions:
        alpha = Alpha(**definition)
        logger.info("[因子表达树] %s = %s\n%s", alpha.name, alpha.formula, format_tree(alpha.parse()))
    logger.info("[因子流程] 开始计算因子，workers=%d", options.workers)
    calculation_started = perf_counter()
    factors = engine.calculate_parallel(market, workers=options.workers)
    calculate_seconds = perf_counter() - calculation_started
    logger.info("[因子流程] 因子计算完成：行数=%d，耗时=%.3f 秒", factors.height, calculate_seconds)
    root = Path(options.output_root)
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("batch_%Y%m%dT%H%M%SZ_"), dir=root))
    manifest = {
        "status": "running", "input": asdict(setting), "alphas": definitions,
        "config": asdict(options), "runtime": runtime.raw,
        "polars_version": pl.__version__, "polars_threads": pl.thread_pool_size(),
        "market_owner": "ModuleEngine.market.market_store",
        "partitioning": "formula groups; every group sees the complete market interval",
        "warmup": "uses only configured interval; unavailable history remains null",
        "cross_section": "available observations at each date; missing bars are not filled",
    }
    summary = {
        "rows": market.height, "symbols": market["vt_symbol"].n_unique(),
        "dates": market["datetime"].n_unique(), "factors": len(engine.definitions),
        "first": market["datetime"].min().isoformat(), "last": market["datetime"].max().isoformat(),
        "read_seconds": round(read_seconds, 6), "calculate_seconds": round(calculate_seconds, 6),
        "market_snapshot_id": loaded.snapshot.snapshot_id, "market_reused": loaded.reused,
        "market_load_seconds": round(loaded.snapshot.load_seconds, 6),
        "output": str(output),
    }
    try:
        factor_path = output / "factors.parquet"
        factors.write_parquet(factor_path)
        summary["factor_file"] = str(factor_path)
        if evaluation is not None:
            logger.info("[因子流程] 开始因子评价")
            from vnpy.alpha.modeling.modeling_runtime_evaluation import evaluate_frames
            from vnpy.alpha.alpha_time_split import build_session_split
            split = build_session_split(market["datetime"].to_list(), runtime.time_split)
            evaluation = replace(evaluation, train_fraction=runtime.time_split.train_fraction)
            summary["evaluation"] = evaluate_frames(
                market, factors, definitions, evaluation,
                split=split,
                context={"runtime": runtime.raw, "input": asdict(setting),
                         "factor_source": "history batch result reused without rereading or recalculating"},
            )
        if on_factors_ready is not None:
            logger.info("[因子流程] 开始模型训练和预测")
            summary.update(on_factors_ready(factors, market, output))
            logger.info("[因子流程] 模型训练和预测完成：输出=%s", output)
        summary["elapsed_seconds"] = round(perf_counter() - started, 6)
        manifest.update(summary, status="complete")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    return summary
