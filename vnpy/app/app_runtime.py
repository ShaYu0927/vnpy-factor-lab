"""Dispatch configured workflows and manage application resources."""

from __future__ import annotations

from types import TracebackType

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.mining import mining_runtime
from vnpy.alpha.mining.mining_replay import run_genetic_replay
from vnpy.alpha.modeling.modeling_event_runtime import register_model_module
from vnpy.alpha.modeling.modeling_runtime_evaluation import run_factor_evaluation
from vnpy.config.config_runtime_config import RunMode, RuntimeConfig
from vnpy.datafeed.datafeed_data_market_module import unregister_market_module
from vnpy.event.event_engine import ModuleEngine
from vnpy.factor.factor_history_batch import run_history_batch
from vnpy.factor.factor_history_batch_module import run_batch_via_events
from vnpy.factor.factor_parquet_batch_runner import calculate_imported_alphas, import_parquet_history
from vnpy.factor.factor_pool_runtime import run_pool_replay
from vnpy.replay.replay_parquet import ParquetReplay, parse_symbols


class ApplicationRuntime:
    """Keep one module engine across runs; release it when the application exits."""

    def __init__(self, module_engine: ModuleEngine | None = None) -> None:
        self.module_engine = module_engine if module_engine is not None else ModuleEngine()
        self.replay = ParquetReplay(self.module_engine)

    def __enter__(self) -> ApplicationRuntime:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None,) -> None:
        self.close()

    def close(self) -> None:
        """Stop event workers and release the cached market snapshot."""
        try:
            self.module_engine.stop_all()
        finally:
            unregister_market_module(self.module_engine)

    def run(self, config: RuntimeConfig) -> dict | None:
        """
        根据配置执行全市场批量计算、Parquet 导入或历史数据回放。

        启用 factor_pool 时加载冻结组合，沿用因子与策略事件链发布组合因子。
        启用 genetic_search 时先按训练评分冻结候选，再预热历史并回放留出段。
        否则解析固定公式，按 expression_iteration 配置生成并合并候选。
        启用 history_batch 时直接读取列式行情并计算全部因子。
        启用 parquet_import 时导入行情并计算全部公式；否则将同一组
        公式送入现有因子、策略事件链。未启用表达式迭代时沿用固定公式。
        """
        if config.mode != RunMode.PARQUET:
            raise ValueError("only local parquet mode is supported")
        config = config.prepared()
        options = config.options
        setting = config.parquet
        if options.factor_pool is not None:
            return run_pool_replay(config, options.factor_pool, replay=self.replay.run)
        if options.genetic_search is not None:
            return run_genetic_replay(config, options.genetic_search, replay=self.replay.run)

        evaluation = options.factor_evaluation
        resolved = mining_runtime.prepare_runtime_alphas(config)
        raw_alphas = resolved.as_config()
        alpha_engine = None
        if raw_alphas:
            alpha_engine = AlphaEngine(resolved.definitions)
        if evaluation is not None and alpha_engine is None:
            raise ValueError("factor evaluation requires at least one alpha")
        batch_options = options.history_batch
        if batch_options is not None:
            if alpha_engine is None:
                raise ValueError("history batch requires at least one alpha")
            if options.modeling.get("enabled", False):
                register_model_module(self.module_engine, options.modeling)
                return run_batch_via_events(self.module_engine, config, batch_options,
                                            alpha_engine, raw_alphas, evaluation=evaluation,
                                            modeling=options.modeling)
            return run_history_batch(config, batch_options, alpha_engine, raw_alphas,
                                     module_engine=self.module_engine, evaluation=evaluation)
        if options.parquet_import.get("enabled", False):
            snapshot = import_parquet_history(setting, options.parquet_import)
            if alpha_engine is not None:
                calculate_imported_alphas(snapshot, alpha_engine)
            if evaluation is not None:
                return {"import": snapshot, "evaluation": run_factor_evaluation(
                    config, evaluation, alpha_engine, raw_alphas, snapshot=snapshot,
                )}
            return

        if alpha_engine is not None and alpha_engine.requires_cross_section and not parse_symbols(setting.symbols):
            raise ValueError("cross-sectional replay requires an explicit parquet.symbols universe")
        if resolved.generated_names:
            result = self.replay.run(setting, alphas=raw_alphas, optional_alphas=resolved.generated_names)
        else:
            result = self.replay.run(setting, alphas=raw_alphas)
        if evaluation is not None:
            result["evaluation"] = run_factor_evaluation(config, evaluation, alpha_engine, raw_alphas)
        return result
