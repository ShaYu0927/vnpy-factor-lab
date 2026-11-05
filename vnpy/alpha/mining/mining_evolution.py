"""Run genetic factor search against the configured Parquet market sample."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from vnpy.alpha.mining.mining_config import SearchSpace, runtime_iteration_config
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_engine import EvolutionEngine
from vnpy.alpha.mining.ga.ga_warm_start import WarmStartEvolutionEngine
from vnpy.alpha.mining.ga.ga_population import Fitness, Individual
from vnpy.alpha.mining.ga.ga_fitness import FitnessEvaluator
from vnpy.alpha.mining.mining_calculator import VnpyAlphaCalculator
from vnpy.alpha.mining.mining_pool import PoolConfig, SynergisticAlphaPool
from vnpy.alpha.alpha_domain import MarketFrame, SessionSplit
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, RuntimeConfig, load_runtime_config
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed


@dataclass(frozen=True)
class EvolutionResult:
    """Results available to the caller without creating run files."""

    split: SessionSplit
    candidates: tuple[Individual, ...]
    seed_admission: tuple[dict, ...]
    holdout: tuple[tuple[Individual, Fitness], ...]
    pool: dict | None = None
    seed_runs: tuple[dict, ...] = ()


def run(
    config_path: str | Path, *, population: int | None = None,
    generations: int | None = None, strategy: str | None = None,
    elite_size: int | None = None,
) -> EvolutionResult:
    """Search on training data and evaluate its leaders on holdout in memory."""
    source = Path(config_path).expanduser().resolve()
    runtime = load_runtime_config(source)
    values = dict(runtime.raw.get("genetic_search", {}).get("evolution", {}))
    for name, value in (("population_size", population), ("generations", generations),
                        ("strategy", strategy), ("elite_size", elite_size)):
        if value is not None:
            values[name] = value
    options = EvolutionConfig(train_fraction=runtime.time_split.train_fraction, **values)
    return search(runtime, options)


def search(
    runtime: RuntimeConfig,
    options: EvolutionConfig,
    *,
    search_space: SearchSpace | None = None,
    evaluate_holdout: bool = True,
    on_generation=None,
    pool_config: PoolConfig | None = None,
) -> EvolutionResult:
    """Share the genetic engine between the CLI and the replay orchestrator."""
    if options.train_fraction != runtime.time_split.train_fraction:
        raise ValueError("genetic search must use runtime.time_split.train_fraction")
    iteration = runtime_iteration_config(
        runtime.raw.get("expression_iteration", {}), runtime.config_dir
    )
    if search_space is None:
        # Genetic search consumes the configured space even when independent
        # random expression generation is disabled.
        search_space = (iteration.search_space if iteration is not None else
                        SearchSpace(**runtime.raw.get("expression_iteration", {}).get("search_space", {})))
    setting = runtime.parquet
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

    # 创建评分器和遗传搜索引擎
    evaluator = FitnessEvaluator(market.frame, options, split=split)
    seed_alphas = runtime.raw.get("alphas", [])
    if not isinstance(seed_alphas, list):
        raise ValueError("alphas must be a list of name/formula objects")
    engine_type = WarmStartEvolutionEngine if options.strategy == "warm_start" else EvolutionEngine
    engine = engine_type(
        search_space,
        options, evaluator, seed_alphas=seed_alphas,
    )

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
        if pool is not None:
            # Preserve generation order; do not prefilter by single-factor IC.
            for item in created:
                pool.try_add(item.candidate.to_alpha())
            summary = {**summary, "pool_size": len(pool.alphas),
                       "pool_ic": pool.metrics.mean_ic, "pool_version": pool.version}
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
                           tuple(engine.seed_runs) if isinstance(engine, WarmStartEvolutionEngine) else ())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--population", type=int)
    parser.add_argument("--generations", type=int)
    parser.add_argument("--elite-size", type=int)
    parser.add_argument("--strategy", choices=("random_gp", "warm_start"))
    args = parser.parse_args()
    result = run(args.config, population=args.population, generations=args.generations,
                 strategy=args.strategy, elite_size=args.elite_size)
    admitted = sum(row["status"] == "admitted" for row in result.seed_admission)
    print(
        f"train={result.split.train_count} sessions, "
        f"holdout={len(result.split.dates_for('holdout'))} sessions, "
        f"seeds={admitted}/{len(result.seed_admission)}, "
        f"candidates={len(result.candidates)}, "
        f"best_training_score={max(item.fitness.score for item in result.candidates):.6f}"
    )
    for seed_run in result.seed_runs:
        print(f"seed={seed_run['seed_name']}, generations={seed_run['generations']}, "
              f"best={seed_run['best']['score']:.6f}, stop={seed_run['stop_reason']}")


if __name__ == "__main__":
    main()
