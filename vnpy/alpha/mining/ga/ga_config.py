"""Configuration for bounded genetic factor search."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class EvolutionConfig:
    # 种群与演化参数
    population_size: int = 100           # 每代种群中的候选因子数量
    generations: int = 11               # 演化代数
    elite_size: int = 10                 # 每代直接保留的优秀因子数量
    tournament_size: int = 3             # 锦标赛选择时，每次参与比较的候选数量
    attempts_per_generation: int = 20_000  # 每代生成候选的最大尝试次数，避免无效或重复候选导致无限重试

    # 未来收益标签参数
    period: int = 1                     # 入场后持有的共享交易日数
    entry_offset: int = 1               # 信号收盘后，延迟多少个共享交易日入场

    # 训练与评估参数
    train_fraction: float = 0.7          # 按时间划分时，训练段占比为 70%
    min_assets: int = 10                 # 每日计算横截面 IC 所需的最少有效股票数
    min_days: int = 10                   # 评估因子所需的最少有效 IC 日期数
    holdout_top: int = 20                # 按训练评分选取前多少个候选，进入留出段评估

    # 随机性控制
    seed: int = 42                      # 随机种子，用于复现实验中的随机过程

    # 适应度评分参数
    stability_weight: float = 0.25       # 稳定性项的权重，具体计算方式由评分器定义
    complexity_penalty: float = 0.01     # 表达式复杂度惩罚系数，用于抑制过于复杂的因子

    # The original strategy remains available for existing callers.
    strategy: str = "random_gp"
    point_mutation_probability: float = 0.55
    crossover_probability: float = 0.45
    # 每个 warm-start 种子最多评价的剪枝候选数；0 表示关闭。
    pruning_max_evaluations: int = 0
    pruning_max_ic_loss: float = 0.005

    def __post_init__(self) -> None:
        """
        @brief 检查遗传搜索的种群规模、概率和搜索限制。
        """
        if (isinstance(self.pruning_max_evaluations, bool)
                or not isinstance(self.pruning_max_evaluations, int)
                or self.pruning_max_evaluations < 0):
            raise ValueError("pruning_max_evaluations must be a nonnegative integer")
        if (isinstance(self.pruning_max_ic_loss, bool)
                or not isinstance(self.pruning_max_ic_loss, (int, float))
                or not isfinite(self.pruning_max_ic_loss) or self.pruning_max_ic_loss < 0):
            raise ValueError("pruning_max_ic_loss must be a nonnegative finite number")
        if not isinstance(self.strategy, str) or self.strategy not in {"random_gp", "warm_start"}:
            raise ValueError("strategy must be random_gp or warm_start")
        for name in ("point_mutation_probability", "crossover_probability"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and between zero and one")
        if self.point_mutation_probability + self.crossover_probability > 1:
            raise ValueError("point mutation and crossover probabilities must sum to at most one")
        integer_fields = (
            "population_size", "generations", "elite_size", "tournament_size",
            "attempts_per_generation", "period", "entry_offset", "min_assets",
            "min_days", "holdout_top",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.elite_size >= self.population_size:
            raise ValueError("elite_size must be smaller than population_size")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must not exceed population_size")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(self.train_fraction, (int, float)) or not 0 < self.train_fraction < 1:
            raise ValueError("train_fraction must be between zero and one")
        for name in ("stability_weight", "complexity_penalty"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a nonnegative finite number")


def parse_evolution_config(raw: object, *, train_fraction: float) -> EvolutionConfig:
    """
    @brief Apply the shared time split to the configured GP parameters.

    @param raw (object)
    @param train_fraction (float)
    """
    if not isinstance(raw, dict):
        raise ValueError("genetic_search.evolution must be an object")
    if "train_fraction" in raw:
        raise ValueError("use time_split.train_fraction for genetic search")
    try:
        return EvolutionConfig(train_fraction=train_fraction, **raw)
    except TypeError as exc:
        raise ValueError(f"invalid genetic_search.evolution: {exc}") from exc
