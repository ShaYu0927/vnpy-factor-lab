"""Configuration types and parsers shared by the loader and workflow modules."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import TYPE_CHECKING

from vnpy.alpha.alpha_time_split import TimeSplitConfig
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig, parse_evolution_config
from vnpy.alpha.mining.mining_config import positive_int

if TYPE_CHECKING:
    from .config_runtime_config import ParquetConfig


@dataclass(frozen=True)
class GeneticReplayConfig:
    evolution: EvolutionConfig
    select_top: int
    output_root: str
    diversity_threshold: float | None = None
    llm_config: Path | None = None
    database_path: Path | None = None


def parse_genetic_replay_config(raw: object, config_dir: Path, time_split: TimeSplitConfig,) -> GeneticReplayConfig | None:
    """
    @brief 解析遗传搜索、因子候选数量和进化策略配置。

    @param raw (object)
    @param config_dir (Path)
    @param time_split (TimeSplitConfig)
    """
    if not isinstance(raw, dict):
        raise ValueError("genetic_search must be an object")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("genetic_search.enabled must be a boolean")
    if not enabled:
        return None
    if set(raw) - {"enabled", "evolution", "select_top", "output_root", "diversity", "llm_config", "database_path"}:
        raise ValueError("unknown genetic_search option")
    evolution = parse_evolution_config(raw.get("evolution", {}), train_fraction=time_split.train_fraction)
    select_top = raw.get("select_top", 5)
    positive_int("genetic_search.select_top", select_top)
    output = raw.get("output_root", "../data/alpha_evolution")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("genetic_search.output_root must be a nonempty path")
    root = Path(output).expanduser()
    if not root.is_absolute():
        root = config_dir / root
    diversity = raw.get("diversity", {})
    if not isinstance(diversity, dict) or set(diversity) - {"enabled", "max_correlation"}:
        raise ValueError("invalid genetic_search.diversity")
    enabled_diversity = diversity.get("enabled", False)
    threshold = diversity.get("max_correlation", 0.9)
    if not isinstance(enabled_diversity, bool) or isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
        raise ValueError("diversity requires a boolean enabled and max_correlation in (0, 1]")
    llm_config = raw.get("llm_config")
    if llm_config is not None:
        if not isinstance(llm_config, str) or not llm_config.strip():
            raise ValueError("genetic_search.llm_config must be a path or null")
        if evolution.strategy != "warm_start":
            raise ValueError("LLM review requires the warm_start strategy")
        llm_config = (config_dir / Path(llm_config.strip()).expanduser()).resolve()
    database_path = raw.get("database_path")
    if database_path is not None:
        if not isinstance(database_path, str) or not database_path.strip():
            raise ValueError("genetic_search.database_path must be a path or null")
        database_path = (config_dir / Path(database_path.strip()).expanduser()).resolve()
    return GeneticReplayConfig(evolution, select_top, str(root.resolve()),
                               float(threshold) if enabled_diversity else None, llm_config, database_path)


@dataclass(frozen=True)
class FactorEvaluationConfig:
    periods: tuple[int, ...] = (1, 5, 10)
    entry_offset: int = 1
    quantiles: int = 5
    min_assets: int = 10
    train_fraction: float = 0.7
    output_root: str = "../data/alpha_evaluation"

    def __post_init__(self):
        """
        @brief 校验因子评价的样本和分组参数。
        """
        if not isinstance(self.periods, (list, tuple)) or not self.periods:
            raise ValueError("factor_evaluation.periods must be a non-empty list")
        for value in (*self.periods, self.entry_offset, self.quantiles, self.min_assets):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("evaluation periods, entry_offset, quantiles and min_assets must be positive integers")
        if self.quantiles < 2 or self.min_assets < self.quantiles:
            raise ValueError("factor_evaluation requires min_assets >= quantiles >= 2")
        object.__setattr__(self, "periods", tuple(sorted(set(self.periods))))
        if isinstance(self.train_fraction, bool) or not isinstance(self.train_fraction, (int, float)) or not math.isfinite(self.train_fraction) or not 0 < self.train_fraction < 1:
            raise ValueError("factor_evaluation.train_fraction must be between zero and one")
        if not isinstance(self.output_root, str) or not self.output_root.strip():
            raise ValueError("factor_evaluation.output_root must be a non-empty path")


def parse_evaluation_config(raw: object, base_dir: Path, *, time_split: TimeSplitConfig | None = None) -> FactorEvaluationConfig | None:
    """
    @brief 解析因子评价选项和未来收益周期。

    @param raw (object)
    @param base_dir (Path)
    @param time_split (TimeSplitConfig | None)
    """
    if not isinstance(raw, dict):
        raise ValueError("factor_evaluation must be an object")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("factor_evaluation.enabled must be a boolean")
    if not enabled:
        return None
    raw = dict(raw)
    if time_split is not None:
        if "train_fraction" in raw and raw["train_fraction"] != time_split.train_fraction:
            raise ValueError("conflicting train_fraction settings")
        raw["train_fraction"] = time_split.train_fraction
    try:
        config = FactorEvaluationConfig(**{key: value for key, value in raw.items() if key != "enabled"})
    except TypeError as exc:
        raise ValueError(f"invalid factor_evaluation configuration: {exc}") from exc
    root = Path(config.output_root).expanduser()
    if not root.is_absolute():
        root = base_dir / root
    return replace(config, output_root=str(root.resolve()))


@dataclass(frozen=True)
class HistoryBatchConfig:
    workers: int = 1
    output_root: str = ""


def parse_history_batch_config(raw, config_dir: Path) -> HistoryBatchConfig | None:
    """
    @brief 解析历史批量计算的输出及并行设置。

    @param raw (dict[str, Any])
    @param config_dir (Path)
    """
    if not isinstance(raw, dict):
        raise ValueError("history_batch must be an object")
    if set(raw) - {"enabled", "workers", "output_root"}:
        raise ValueError("unknown history_batch option")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("history_batch enabled must be a boolean")
    workers = raw.get("workers", 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("history_batch workers must be a positive integer")
    root = raw.get("output_root", "../data/history_batch")
    if not isinstance(root, str) or not root.strip():
        raise ValueError("history_batch output_root must be a nonempty string")
    path = Path(root).expanduser()
    if not path.is_absolute():
        path = config_dir / path
    return HistoryBatchConfig(workers, str(path.resolve())) if enabled else None


@dataclass(frozen=True)
class PoolReplayConfig:
    path: Path
    name: str
    output_root: Path


def parse_factor_pool_config(raw: object, config_dir: Path) -> PoolReplayConfig | None:
    """
    @brief 解析冻结因子池回放的文件及运行参数。

    @param raw (object)
    @param config_dir (Path)
    """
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
        """
        @brief 将因子池回放中的相对路径解析为绝对路径。

        @param value (str)
        """
        target = Path(value).expanduser()
        return (target if target.is_absolute() else config_dir / target).resolve()

    return PoolReplayConfig(resolve(path), name, resolve(root))


def validate_pool_replay(raw: dict, setting: ParquetConfig) -> None:
    """
    @brief 检查因子池回放配置与其他运行选项是否冲突。

    @param raw (dict)
    @param setting (ParquetConfig)
    """
    for branch in ("genetic_search", "expression_iteration", "history_batch", "parquet_import", "factor_evaluation"):
        if raw.get(branch, {}).get("enabled", False):
            raise ValueError(f"factor_pool requires frozen replay; disable {branch}.enabled")
    if setting.frequency != "1d":
        raise ValueError("factor_pool requires daily bars")
    if not setting.symbols or not setting.symbols.strip():
        raise ValueError("factor_pool requires an explicit parquet.symbols universe")
