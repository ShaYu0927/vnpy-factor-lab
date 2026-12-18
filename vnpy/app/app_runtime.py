"""
@brief 按运行配置调度因子研究任务，并管理事件引擎和行情资源。
"""

from __future__ import annotations

import json
from types import TracebackType

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.alpha.mining.mining_pool import PoolConfig
from vnpy.alpha.mining import mining_runtime
from vnpy.alpha.mining.mining_evolution import search
from vnpy.alpha.model.model_factory import resolve_model_class
from vnpy.common.common_logger import get_logger
from vnpy.alpha.modeling.modeling_event_runtime import register_model_module
from vnpy.config.config_runtime_config import RunMode, RuntimeConfig
from vnpy.datafeed.datafeed_data_market_module import unregister_market_module
from vnpy.event.event_engine import ModuleEngine
from vnpy.factor.factor_history_batch import run_history_batch
from vnpy.factor.factor_history_batch_module import run_batch_via_events
from vnpy.factor.factor_parquet_batch_runner import calculate_imported_alphas, import_parquet_history
from vnpy.factor.factor_pool_runtime import run_pool_replay
from vnpy.replay.replay_parquet import ParquetReplay, parse_symbols
from vnpy.strategy.strategy_ranking import register_ranking_module


class ApplicationRuntime:
    """
    @brief 在多次运行间复用事件引擎，并在应用退出时释放资源。
    """

    def __init__(self, module_engine: ModuleEngine | None = None) -> None:
        """
        @brief 初始化应用运行时和 Parquet 行情回放器。

        @param module_engine (ModuleEngine | None) 可选的事件引擎，传入 None 时创建一个新引擎。
        @return None。
        """
        self.module_engine = module_engine if module_engine is not None else ModuleEngine()
        self.replay = ParquetReplay(self.module_engine)

    def __enter__(self) -> ApplicationRuntime:
        """
        @brief 进入应用运行上下文。

        @return 当前应用运行时实例。
        """
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None,) -> None:
        """
        @brief 退出运行上下文并清理资源。

        @param exc_type (type[BaseException] | None) 上下文中抛出的异常类型，正常退出时为 None。
        @param exc_value (BaseException | None) 异常实例，正常退出时为 None。
        @param traceback (TracebackType | None) 异常回溯，正常退出时为 None。
        @return None，原异常继续向调用方传播。
        """
        self.close()

    def close(self) -> None:
        """
        @brief 停止模块工作线程并注销行情模块，释放缓存的行情快照。

        @return None。
        """
        try:
            self.module_engine.stop_all()
        finally:
            unregister_market_module(self.module_engine)

    def run(self, config: RuntimeConfig) -> dict | None:
        """
        @brief 根据配置执行因子池回放、GP 搜索、历史批量计算、Parquet 导入或普通回放。

        @param config (RuntimeConfig) 本次运行的行情、因子及工作流配置。
        @return 所选分支的结果字典。GP 分支在 genetic_search 键下返回
            EvolutionResult。仅执行 Parquet 导入及因子计算时返回 None。
        """
        if config.mode != RunMode.PARQUET:
            raise ValueError("only local parquet mode is supported")
        config = config.prepared()
        options = config.options
        setting = config.parquet
        if options.factor_pool is not None:
            return run_pool_replay(config, options.factor_pool, replay=self.replay.run)
        if options.modeling.get("enabled", False):
            return self._run_training(config)
        if options.genetic_search is not None:
            # GP 分支在训练段完成演化后直接返回候选和诊断。
            result = search(
                config, options.genetic_search.evolution, evaluate_holdout=False,
                module_engine=self.module_engine,
            )
            get_logger("main.genetic_search").info(
                "GP search completed with %d candidates", len(result.candidates),
            )
            return {"genetic_search": result}

        evaluation = options.factor_evaluation
        if evaluation is not None:
            from vnpy.alpha.modeling.modeling_runtime_evaluation import run_factor_evaluation
        # 批量计算、导入计算和普通回放共用解析后的因子配置。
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

    def _run_training(self, config: RuntimeConfig) -> dict:
        """
        @brief 固定公式、已有池和本次搜索产生的池共用同一批量训练流程。

        @param config (RuntimeConfig)
        """
        options = config.options
        modeling = options.modeling
        # 在耗时的搜索与可选评价前检查训练依赖。
        resolve_model_class(modeling.get("model", {}).get("name", "transformer"))
        genetic = options.genetic_search
        path = modeling.get("factors", {}).get("pool")
        pool = None
        evolution = None
        if genetic is not None:
            evolution = search(
                config, genetic.evolution, evaluate_holdout=False,
                pool_config=PoolConfig(capacity=genetic.select_top), module_engine=self.module_engine,
            )
            if not evolution.pool or not evolution.pool.get("alphas"):
                raise ValueError("genetic_search selected no training factors")
            pool = FrozenAlphaPool.from_bytes(json.dumps(evolution.pool, ensure_ascii=False).encode())
        elif path:
            pool = FrozenAlphaPool.load(path)

        if pool is not None:
            resolved = mining_runtime.RuntimeAlphas(pool.alphas)
        else:
            resolved = mining_runtime.prepare_runtime_alphas(config)
        if not resolved.definitions:
            raise ValueError("history batch requires at least one alpha")
        engine = AlphaEngine(resolved.definitions)
        if (modeling.get("backtest") or {}).get("enabled", False):
            modeling = {**modeling, "prediction_target": register_ranking_module(self.module_engine)}
        register_model_module(self.module_engine, modeling)
        summary = run_batch_via_events(
            self.module_engine, config, options.history_batch, engine, resolved.as_config(),
            evaluation=options.factor_evaluation, modeling=modeling, pool=pool,
        )
        if evolution is not None:
            summary["genetic_search"] = evolution
        return summary
