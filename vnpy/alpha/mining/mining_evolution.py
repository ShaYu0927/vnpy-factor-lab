"""
@brief 使用配置指定的 Parquet 行情执行遗传因子搜索。
"""

from __future__ import annotations

import polars as pl
from contextlib import nullcontext
from dataclasses import asdict, dataclass

from vnpy.alpha.mining.mining_config import SearchSpace
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_engine import EvolutionEngine
from vnpy.alpha.mining.ga.ga_warm_start import WarmStartEvolutionEngine
from vnpy.alpha.mining.ga.ga_population import Fitness, Individual
from vnpy.alpha.mining.ga.ga_fitness import FitnessEvaluator
from vnpy.alpha.mining.mining_calculator import VnpyAlphaCalculator
from vnpy.alpha.mining.mining_pool import PoolConfig, SynergisticAlphaPool
from vnpy.alpha.alpha_domain import MarketFrame, SessionSplit
from vnpy.config.config_runtime_config import RuntimeConfig
from vnpy.database.database_evolution import EvolutionArchive
from vnpy.datafeed.datafeed_data_market_module import load_market_snapshot
from vnpy.event.event_engine import ModuleEngine
from vnpy.alpha.mining.mining_schema import tree_fingerprint
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed


@dataclass(frozen=True)
class EvolutionResult:
    """
    @brief 保存交易日切分、演化候选和种子诊断，以及按需返回的留出评分、协同池和训练行情。
    """

    split: SessionSplit
    candidates: tuple[Individual, ...]
    seed_admission: tuple[dict, ...]
    holdout: tuple[tuple[Individual, Fitness], ...]
    pool: dict | None = None
    seed_runs: tuple[dict, ...] = ()
    training_market: pl.DataFrame | None = None
    archive_run_id: str | None = None


def search(
    runtime: RuntimeConfig,
    options: EvolutionConfig,
    *,
    search_space: SearchSpace | None = None,
    evaluate_holdout: bool = True,
    on_generation=None,
    pool_config: PoolConfig | None = None,
    retain_training_market: bool = False,
    module_engine: ModuleEngine | None = None,
) -> EvolutionResult:
    """
    @brief 加载行情并按交易日切分，在训练段运行遗传因子搜索。

    @param runtime (RuntimeConfig) 提供行情范围、时间切分与种子公式的运行配置。
    @param options (EvolutionConfig) 控制演化策略、种群规模与适应度评分的配置。
    @param search_space (SearchSpace | None) 可选的表达式搜索空间，传入 None 时使用运行配置中的搜索空间。
    @param evaluate_holdout (bool) 是否在留出段对训练排名靠前的候选评分。
    @param on_generation (Callable[[int, list[Individual], dict], None] | None) 可选的进度回调，接收演化引擎给出的代数或事件序号、新增个体列表和摘要。
    @param pool_config (PoolConfig | None) 可选的协同因子池配置，传入时逐代将新增候选提交给因子池。
    @param retain_training_market (bool) 是否在结果中附带训练行情表。
    @param module_engine (ModuleEngine | None)
    @return EvolutionResult，包含时间切分、候选、种子诊断及按参数启用的附加结果。
    """
    if options.train_fraction != runtime.time_split.train_fraction:
        raise ValueError("genetic search must use runtime.time_split.train_fraction")
    settings = runtime.options
    if search_space is None:
        # Genetic search consumes the configured space even when independent
        # random expression generation is disabled.
        search_space = settings.search_space
    setting = runtime.parquet
    genetic_search = settings.genetic_search
    database_path = genetic_search.database_path if genetic_search is not None else None
    snapshot_id = None
    if module_engine is not None:
        snapshot = load_market_snapshot(module_engine, setting).snapshot
        market, snapshot_id = snapshot.frame, snapshot.snapshot_id
    else:
        market = ParquetDataFeed(setting.root).load_frame(
            start=setting.start,
            end=setting.end,
            symbols=setting.symbols,
            markets=setting.markets,
            frequency=setting.frequency,
            skip_zero_volume=setting.skip_zero_volume,
            skip_invalid_ohlc=setting.skip_invalid_ohlc,
            allow_missing_years=setting.allow_missing_years,
        )
    if market.is_empty():
        raise ValueError("no market data available for genetic search")
    market = MarketFrame(market)
    split = market.split(runtime.time_split)

    archive_context = (
        EvolutionArchive(database_path, snapshot_id, split.as_dict(), market.frame)
        if database_path is not None else nullcontext()
    )
    with archive_context as archive:
        # 创建评分器和遗传搜索引擎
        evaluator = FitnessEvaluator(market.frame, options, split=split)
        if archive is not None:
            def record_score(tree, segment, fitness, values):
                """
                @brief 向本轮归档记录候选评分及其计算结果。

                @param tree (Node)
                @param segment (str)
                @param fitness (Fitness)
                @param values (pl.DataFrame | None)
                """
                archive.record_score(tree_fingerprint(tree), tree.to_formula(), segment, asdict(fitness), values)

            evaluator.on_score = record_score
        if options.strategy == "warm_start":
            review_population = None
            if genetic_search is not None and genetic_search.llm_config is not None:
                from .mining_llm_review import build_population_reviewer

                review_population = build_population_reviewer(genetic_search.llm_config, options)
            engine = WarmStartEvolutionEngine(
                search_space, options, evaluator, seed_alphas=settings.alphas,
                review_population=review_population,
            )
        else:
            engine = EvolutionEngine(search_space, options, evaluator, seed_alphas=settings.alphas)

        pool = None
        if pool_config is not None:
            calculator = VnpyAlphaCalculator(
                evaluator.training_market, evaluator.training_labels,
                train_end=split.holdout_start, warmup_bars=engine.space.max_lookback,
                min_assets=options.min_assets, min_days=options.min_days,
                cache_size=pool_config.capacity + 1,
            )
            pool = SynergisticAlphaPool(calculator, pool_config)

        def generation_finished(generation: int, created: list[Individual], summary: dict) -> None:
            """
            @brief 将新增候选提交给已启用的协同池，并向调用方转发演化进度。

            @param generation (int) 演化引擎给出的代数或事件序号。
            @param created (list[Individual]) 本次回调报告的新增个体列表。
            @param summary (dict) 演化摘要，启用协同池时转发的摘要会附带池状态。
            @return None。
            """
            if pool is not None:
                # Preserve generation order; do not prefilter by single-factor IC.
                for item in created:
                    pool.try_add(item.candidate.to_alpha())
                summary = {**summary, "pool_size": len(pool.alphas),
                           "pool_ic": pool.metrics.mean_ic, "pool_version": pool.version}
            if archive is not None:
                archive.record_generation(generation, summary, [item.record() for item in created])
            if on_generation is not None:
                on_generation(generation, created, summary)

        candidates = tuple(engine.run(on_generation=generation_finished))
        leaders = sorted(candidates, key=lambda item: item.fitness.score, reverse=True)[
            : options.holdout_top
        ]
        holdout = tuple(
            (item, evaluator.score(item.candidate.tree, holdout=True)) for item in leaders
        ) if evaluate_holdout else ()
        return EvolutionResult(split, candidates, tuple(engine.seed_admission), holdout,
                               pool.to_dict() if pool is not None else None,
                               tuple(engine.seed_runs) if isinstance(engine, WarmStartEvolutionEngine) else (),
                               evaluator.training_market if retain_training_market else None,
                               archive.run_id if archive is not None else None)
