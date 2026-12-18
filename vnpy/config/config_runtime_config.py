from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
import os
from pathlib import Path
from typing import Any

from vnpy.alpha.alpha_formula import enabled_alpha_records
from vnpy.alpha.alpha_time_split import TimeSplitConfig, parse_time_split_config
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig, parse_evolution_config
from vnpy.alpha.mining.mining_config import ExpressionIterationConfig, SearchSpace, runtime_iteration_config

from .config_workflow_options import (
    FactorEvaluationConfig,
    GeneticReplayConfig,
    HistoryBatchConfig,
    PoolReplayConfig,
    parse_evaluation_config,
    parse_factor_pool_config,
    parse_genetic_replay_config,
    parse_history_batch_config,
    validate_pool_replay,
)

DEFAULT_FREQUENCY = "1d"
DEFAULT_FACTOR_MODE = os.getenv("VNPY_FACTOR_MODE", "thread")
DEFAULT_FACTOR_MAX_WORKERS = int(os.getenv("VNPY_FACTOR_MAX_WORKERS", "4"))
DEFAULT_RUNTIME_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config_runtime.json"

EVENT_ML_SIGNAL = "eMlSignal"


class RunMode(str, Enum):
    PARQUET = "parquet"


@dataclass(frozen=True)
class ParquetConfig:
    """Parquet 数据源的读取和处理参数。"""

    root: str                       # Parquet 数据根目录
    start: str                      # 数据起始日期
    end: str                        # 数据结束日期
    symbols: str | None = None      # 股票代码列表；None 表示不按代码筛选
    markets: str = "SHSE,SZSE"       # 要读取的市场
    frequency: str = "1d"           # 数据频率，目前只支持日线
    skip_zero_volume: bool = True   # 跳过成交量为零的记录
    skip_invalid_ohlc: bool = True  # 跳过开高低收价格无效的记录
    allow_missing_years: bool = False  # 是否允许部分年份的数据文件缺失
    max_inflight: int = 5_000       # 同时在处理中的最大任务数
    progress_every: int = 10_000    # 每处理多少条记录报告一次进度
    batch_size: int = 100          # 同一时间点每批处理的股票数量

@dataclass(frozen=True)
class RuntimeOptions:
    """Component settings resolved before a workflow starts."""

    alphas: tuple[dict[str, Any], ...]
    expression_iteration: ExpressionIterationConfig | None
    search_space: SearchSpace
    evolution: EvolutionConfig
    genetic_search: GeneticReplayConfig | None
    factor_evaluation: FactorEvaluationConfig | None
    factor_pool: PoolReplayConfig | None
    history_batch: HistoryBatchConfig | None
    parquet_import: dict[str, Any]
    modeling: dict[str, Any]


@dataclass(frozen=True)
class RuntimeConfig:
    """解析后的运行配置，同时保留原始 JSON 数据。"""

    mode: RunMode
    parquet: ParquetConfig
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    config_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "config", repr=False)
    time_split: TimeSplitConfig = field(default_factory=TimeSplitConfig)
    _options: RuntimeOptions | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def options(self) -> RuntimeOptions:
        """
        @brief 返回已解析的运行配置选项。
        """
        if self._options is not None:
            return self._options
        return _parse_runtime_options(self)

    def prepared(self) -> RuntimeConfig:
        """
        @brief Resolve an in-memory config once for a single run.
        """
        if self._options is not None:
            return self
        prepared = replace(self)
        object.__setattr__(prepared, "_options", _parse_runtime_options(prepared))
        return prepared


def _component_settings(raw: dict[str, Any], name: str) -> dict[str, Any]:
    """
    @brief 按名称读取并校验运行配置中的分组。

    @param raw (dict[str, Any])
    @param name (str)
    """
    section = raw.get(name, {})
    if not isinstance(section, dict) or not isinstance(section.get("enabled", False), bool):
        raise ValueError(f"{name} must be an object with a boolean enabled flag")
    return deepcopy(section)


def _prepare_training_options(
    config: RuntimeConfig, modeling: dict[str, Any], genetic: GeneticReplayConfig | None,
) -> None:
    """
    @brief Validate training sources and resolve paths on a private copy of the settings.

    @param config (RuntimeConfig)
    @param modeling (dict[str, Any])
    @param genetic (GeneticReplayConfig | None)
    """
    if "prediction_target" in modeling:
        raise ValueError("prediction_target is assigned by the application")
    factors = modeling.get("factors", {})
    if not isinstance(factors, dict):
        raise ValueError("modeling.factors must be an object")
    path = factors.get("pool")
    if path is not None:
        if not isinstance(path, str) or not path.strip():
            raise ValueError("modeling.factors.pool must be a nonempty path")
        if genetic is not None:
            raise ValueError("choose genetic_search or modeling.factors.pool, not both")
        modeling["factors"]["pool"] = str((config.config_dir / Path(path).expanduser()).resolve())
    if factors.get("file") or modeling.get("market", {}).get("file"):
        raise ValueError("precomputed file pairs require the modeling_experiment entry point")
    if modeling.get("backtest") is not None:
        backtest = _component_settings(modeling, "backtest")
        if backtest.get("enabled"):
            backtest.setdefault("entry_offset", modeling.get("label", {}).get("entry_offset", 1))
            modeling["backtest"] = backtest
    if genetic is not None:
        split = modeling.setdefault("split", {})
        if not isinstance(split, dict):
            raise ValueError("modeling.split must be an object")
        ratio = split.setdefault("train_ratio", config.time_split.train_fraction)
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not 0 < ratio < 1:
            raise ValueError("modeling.split.train_ratio must be between zero and one")
        split.setdefault("valid_ratio", (1 - ratio) / 2)
        if ratio < config.time_split.train_fraction:
            raise ValueError("genetic_search would overlap modeling validation")
        if genetic.diversity_threshold is not None:
            raise ValueError("genetic_search.diversity is not supported by synergistic pool selection")


def _parse_runtime_options(config: RuntimeConfig) -> RuntimeOptions:
    """
    @brief 将原始配置解析成各工作流的运行选项。

    @param config (RuntimeConfig)
    """
    raw, base = config.raw, config.config_dir
    parquet_import = _component_settings(raw, "parquet_import")
    modeling = _component_settings(raw, "modeling")
    batch = parse_history_batch_config(raw.get("history_batch", {}), base)
    genetic_section = raw.get("genetic_search", {})
    genetic = parse_genetic_replay_config(genetic_section, base, config.time_split)
    pool = parse_factor_pool_config(raw.get("factor_pool", {}), base)
    importing = parquet_import.get("enabled", False)
    training = modeling.get("enabled", False)
    if training:
        if batch is None or pool is not None or importing:
            raise ValueError("event-driven modeling requires history_batch; disable factor_pool replay and parquet_import")
        _prepare_training_options(config, modeling, genetic)
    if batch is not None and importing:
        raise ValueError("history_batch and parquet_import cannot both be enabled")
    if genetic is not None and ((batch is not None and not training) or importing):
        raise ValueError("genetic_search requires replay; disable history_batch and parquet_import")
    if pool is not None:
        validate_pool_replay(raw, config.parquet)

    expression_section = raw.get("expression_iteration", {})
    iteration = runtime_iteration_config(expression_section, base)
    if training and (genetic or modeling.get("factors", {}).get("pool")) and iteration is not None:
        raise ValueError("disable expression_iteration when training from a selected pool")
    try:
        space = (iteration.search_space if iteration is not None
                 else SearchSpace(**expression_section.get("search_space", {})))
    except TypeError as exc:
        raise ValueError(f"invalid expression_iteration.search_space: {exc}") from exc
    evolution = genetic.evolution if genetic is not None else parse_evolution_config(
        genetic_section.get("evolution", {}), train_fraction=config.time_split.train_fraction,
    )
    return RuntimeOptions(
        alphas=tuple(enabled_alpha_records(raw.get("alphas", []))),
        expression_iteration=iteration,
        search_space=space,
        evolution=evolution,
        genetic_search=genetic,
        factor_evaluation=parse_evaluation_config(
            raw.get("factor_evaluation", {}), base, time_split=config.time_split,
        ),
        factor_pool=pool,
        history_batch=batch,
        parquet_import=parquet_import,
        modeling=modeling,
    )


def load_runtime_config(path: str | Path) -> RuntimeConfig:
    """
    @brief 从 JSON 文件加载运行配置，并校验模式及 Parquet 参数。

    Args:
        path: 配置文件路径，支持 ``~`` 和相对路径。

    Returns:
        校验后的运行配置。

    Raises:
        FileNotFoundError: 配置文件不存在。
        ValueError: 缺少运行模式、模式不支持，或 Parquet 配置无效。

    @param path (str | Path)
    """
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"runtime config not found: {config_path.resolve()}")

    with config_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    if not isinstance(raw, dict):
        raise ValueError("runtime config must be an object")
    try:
        mode = RunMode(raw["mode"])
    except KeyError as exc:
        raise ValueError("runtime config is missing 'mode'") from exc
    except ValueError as exc:
        supported = ", ".join(item.value for item in RunMode)
        raise ValueError(f"unsupported runtime mode; expected one of: {supported}") from exc

    section = raw.get(mode.value)
    if not isinstance(section, dict):
        raise ValueError(f"runtime config is missing object section '{mode.value}'")

    try:
        parquet = ParquetConfig(**section)
        if parquet.frequency != "1d":
            raise ValueError("parquet only supports frequency '1d'")
        if parquet.max_inflight <= 0:
            raise ValueError("parquet max_inflight must be greater than zero")
        if parquet.progress_every <= 0:
            raise ValueError("parquet progress_every must be greater than zero")
        if isinstance(parquet.batch_size, bool) or not isinstance(parquet.batch_size, int) or parquet.batch_size <= 0:
            raise ValueError("parquet batch_size must be a positive integer")
    except TypeError as exc:
        raise ValueError(f"invalid '{mode.value}' configuration: {exc}") from exc
    return RuntimeConfig(
        mode=mode, parquet=parquet, raw=raw, config_dir=config_path.parent,
        time_split=parse_time_split_config(raw),
    ).prepared()
