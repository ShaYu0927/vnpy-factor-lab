"""Replay Parquet bars through the factor and strategy event modules."""

from __future__ import annotations

from datetime import datetime
from itertools import groupby, islice
import time

import polars as pl

from vnpy.common.common_logger import get_logger, log_table
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.config.config_runtime_config import DEFAULT_FREQUENCY, ParquetConfig
from vnpy.datafeed.datafeed_data_model import BarData, BarSource
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.event.event_engine import ModuleEngine
from vnpy.event.event_event import EngineEvent, EventType
from vnpy.factor.factor_realtime_module import factor_module_entry
from vnpy.strategy.strategy_module import strategy_engine_module_entry


logger = get_logger("replay")


class ParquetReplay:
    """Own the factor/strategy replay lifecycle on an explicit module engine."""

    def __init__(self, module_engine: ModuleEngine) -> None:
        """
        @brief 创建本地行情回放器并保存使用的模块引擎。

        @param module_engine (ModuleEngine)
        """
        self.module_engine = module_engine

    def setup_modules(self, frequency: str = DEFAULT_FREQUENCY, alphas=None, universe=None, optional_alphas=(),
                      publish_from: datetime | None = None, factor_pool: FrozenAlphaPool | None = None,
                      pool_factor_name: str = "synergy_score") -> None:
        """
        @brief 注册并启动回放所需的事件模块。

        @param frequency (str)
        @param alphas (Sequence[Mapping[str, Any]] | None)
        @param universe (Sequence[str] | None)
        @param optional_alphas (Sequence[str])
        @param publish_from (datetime | None)
        @param factor_pool (FrozenAlphaPool | None)
        @param pool_factor_name (str)
        """
        # A second run in the same interpreter must not retain the previous formulas/cache.
        for name in ("factor", "strategy"):
            if self.module_engine.is_module_started(name):
                raise RuntimeError(f"cannot reconfigure running module: {name}")
        for name in ("factor", "strategy"):
            if self.module_engine.module_exists(name) and not self.module_engine.unregister_module(name):
                raise RuntimeError(f"could not unregister replay module: {name}")

        try:
            self.register_factor_module(
                frequency, alphas=alphas, universe=universe,
                optional_alphas=optional_alphas, publish_from=publish_from,
                factor_pool=factor_pool, pool_factor_name=pool_factor_name,
            )
            self.register_strategy_module()
            for name in ("strategy", "factor"):
                if not self.module_engine.start_module(name):
                    raise RuntimeError(f"could not start replay module: {name}")
        except Exception:
            for name in ("factor", "strategy"):
                if self.module_engine.module_exists(name) and not self.module_engine.unregister_module(name):
                    logger.error("[replay/modules] could not roll back module=%s", name)
            raise

    def register_factor_module(self, frequency: str, alphas=None, universe=None, optional_alphas=(),
                               publish_from: datetime | None = None, factor_pool: FrozenAlphaPool | None = None,
                               pool_factor_name: str = "synergy_score") -> None:
        """
        @brief 注册实时因子模块。

        @param frequency (str)
        @param alphas (Sequence[Mapping[str, Any]] | None)
        @param universe (Sequence[str] | None)
        @param optional_alphas (Sequence[str])
        @param publish_from (datetime | None)
        @param factor_pool (FrozenAlphaPool | None)
        @param pool_factor_name (str)
        """
        if self.module_engine.module_exists("factor"):
            return
        if not alphas:
            logger.warning("[replay/factor] alphas=[]: replay will not calculate factors")

        if not self.module_engine.register_module(
            name="factor",
            entry=factor_module_entry,
            config={
                "frequency": frequency,
                "sample_maxlen": 1000,
                "alphas": alphas or [],
                "optional_alphas": list(optional_alphas),
                "universe": universe,
                "strategy_module": "strategy",
                "enable_print": False,
                "publish_from": publish_from,
                "factor_pool": factor_pool,
                "pool_factor_name": pool_factor_name,
            },
        ):
            raise RuntimeError("could not register replay module: factor")

    def register_strategy_module(self) -> None:
        """
        @brief 注册策略模块。
        """
        if self.module_engine.module_exists("strategy"):
            return

        if not self.module_engine.register_module(
            name="strategy",
            entry=strategy_engine_module_entry,
            config={"strategies": []},
        ):
            raise RuntimeError("could not register replay module: strategy")

    def post_bar(self, bar: BarData, source: str) -> bool:
        """
        @brief 将一条历史行情包装为事件并投递。

        @param bar (BarData)
        @param source (str)
        """
        bar.source = source
        return self.module_engine.post_event(
            target="factor",
            event=EngineEvent(
                event_type=EventType.BAR,
                source=source,
                symbol=bar.symbol,
                data={"bar": bar},
            ),
        )

    def wait_module_idle(self, name: str) -> None:
        """
        @brief 等待目标模块处理完待执行的回放事件。

        @param name (str)
        """
        node = self.module_engine.get_module(name)
        if node is None:
            return
        node._queue.join()
        if node.last_error is not None:
            raise RuntimeError(f"module {name} failed: {node.last_error}") from node.last_error

    def run(self, config: ParquetConfig, alphas=None, optional_alphas=(), *, publish_from: datetime | None = None,
            factor_pool: FrozenAlphaPool | None = None, pool_factor_name: str = "synergy_score") -> dict:
        """
        @brief 将本地 Parquet 历史行情按时间顺序送入因子、策略事件处理流程。
        同一时间点的 K 线分批进入因子模块，因子与策略处理完成后推进时间。
        publish_from 之前只预热因子历史，不向策略发布因子样本。

        @param config (ParquetConfig)
        @param alphas (Sequence[Mapping[str, Any]] | None)
        @param optional_alphas (Sequence[str])
        @param publish_from (datetime | None)
        @param factor_pool (FrozenAlphaPool | None)
        @param pool_factor_name (str)
        """
        started = time.perf_counter()
        # 创建本地读取器，启动因子和策略模块，并解析股票代码筛选条件。
        feed = ParquetDataFeed(config.root)
        symbols = parse_symbols(config.symbols)
        if factor_pool is not None and len(set(symbols)) < factor_pool.min_assets:
            raise ValueError("factor pool replay requires an explicit universe with enough stocks")
        self.setup_modules(frequency=config.frequency, alphas=alphas, universe=symbols or None,
                      optional_alphas=optional_alphas, publish_from=publish_from,
                      factor_pool=factor_pool, pool_factor_name=pool_factor_name)
        # 记录回放的首尾行情、股票数量和累计条数，用于进度与完成日志。
        first_bar: BarData | None = None
        last_bar: BarData | None = None
        symbol_set: set[str] = set()
        count = 0
        warmup_bars = 0

        try:
            # 按日期、市场和代码筛选，迭代时按年份读取并按时间、代码顺序输出。
            bars = feed.iter_history(
                start=config.start,
                end=config.end,
                symbols=symbols,
                markets=config.markets,
                frequency=config.frequency,
                skip_zero_volume=config.skip_zero_volume,
                skip_invalid_ohlc=config.skip_invalid_ohlc,
                allow_missing_years=config.allow_missing_years,
            )
            next_progress = config.progress_every
            for at, same_time in groupby(bars, key=lambda bar: bar.bob):
                while batch := list(islice(same_time, min(config.batch_size, config.max_inflight))):
                    # Drain each bounded batch through both modules. This also keeps
                    # the strategy queue bounded when factor calculation becomes faster.
                    for bar in batch:
                        bar.source = BarSource.PARQUET.value
                        symbol_set.add(bar.symbol)
                    if first_bar is None:
                        # 回放不经过全局行情表；把首批 BAR 排成同样的列供检查。
                        preview = pl.DataFrame([{
                            "datetime": bar.bob,
                            "vt_symbol": bar.symbol,
                            "open": bar.open,
                            "high": bar.high,
                            "low": bar.low,
                            "close": bar.close,
                            "volume": bar.volume,
                            "amount": bar.amount,
                        } for bar in batch[:5]])
                        log_table(preview, title="回放首批行情", logger=logger)
                    if not self.module_engine.post_event("factor", EngineEvent(
                        event_type=EventType.BAR, source=BarSource.PARQUET.value, data={"bars": batch},
                    )):
                        raise RuntimeError("factor queue rejected a Parquet batch")
                    self.wait_module_idle("factor")
                    self.wait_module_idle("strategy")
                    count += len(batch)
                    if publish_from is not None and at < publish_from:
                        warmup_bars += len(batch)
                    first_bar = first_bar or batch[0]
                    last_bar = batch[-1]
                if factor_pool is not None:
                    if not self.module_engine.post_event("factor", EngineEvent(
                        event_type=EventType.BAR, source=BarSource.PARQUET.value, data={"flush_at": at},
                    )):
                        raise RuntimeError("factor queue rejected snapshot completion")
                    self.wait_module_idle("factor")
                if count >= next_progress:
                    logger.info("[replay/progress] bars=%d symbols=%d latest=%s elapsed=%.2fs",
                                count, len(symbol_set), at, time.perf_counter() - started)
                    next_progress = count + config.progress_every

            # 文件读完不代表计算完成：先等因子处理完，再等其下游策略处理完。
            logger.debug("[replay/drain] read complete bars=%d; waiting for factor/strategy queues", count)
            self.wait_module_idle("factor")
            self.wait_module_idle("strategy")
            logger.debug("[replay/complete] bars=%d symbols=%d first=%s last=%s elapsed=%.2fs",
                        count, len(symbol_set), first_bar.bob if first_bar else None,
                        last_bar.bob if last_bar else None, time.perf_counter() - started)
            if not count:
                logger.warning("[replay/empty] no matching bars; check source directory, date range, symbols and filters")
            factor_ctx = self.module_engine.get_context("factor")
            strategy_ctx = self.module_engine.get_context("strategy")
            summary = {
                "bars": count, "symbols": len(symbol_set),
                "first": first_bar.bob.isoformat() if first_bar else None,
                "last": last_bar.bob.isoformat() if last_bar else None,
                "batches": factor_ctx.get_state("calculation_batches", 0),
                "factor_samples": factor_ctx.get_state("sample_count", 0),
                "strategy_samples": strategy_ctx.get_state("received_samples", 0),
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "peak_queues": {name: self.module_engine.get_module(name).peak_queue_size for name in ("factor", "strategy")},
            }
            if publish_from is not None:
                summary.update(publish_from=publish_from.isoformat(), warmup_bars=warmup_bars,
                               replay_bars=count - warmup_bars)
            if factor_pool is not None:
                latest = factor_ctx.get_state("latest_sample")
                summary["factor_pool"] = {
                    **factor_pool.metadata(pool_factor_name),
                    "sections": factor_ctx.get_state("pool_counts", {}),
                    "last_section": factor_ctx.get_state("pool_status", {}),
                    "latest_sample": ({"symbol": latest.symbol, "datetime": latest.datetime.isoformat(),
                                       "features": dict(latest.features)} if latest is not None else None),
                }
            logger.info("[replay/complete] %s", summary)
            return summary
        finally:
            # 回放只管理因子和策略模块；共享行情模块由应用运行实例管理。
            for name in ("factor", "strategy"):
                self.module_engine.stop_module(name)


def parse_symbols(symbols: str | None) -> list[str]:
    """
    @brief 将股票池配置解析为股票代码列表。

    @param symbols (str | None)
    """
    if not symbols:
        return []
    return [item.strip() for item in symbols.split(",") if item.strip()]
