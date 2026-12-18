"""对已有候选因子进行增量筛选，构建允许正负权重的线性组合"""


from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite

import numpy as np
import polars as pl

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.mining.mining_calculator import PoolMetrics, VnpyAlphaCalculator
from vnpy.alpha.mining.mining_schema import tree_fingerprint


@dataclass(frozen=True)
class PoolConfig:
    capacity: int = 10             # 组合池最多保留的因子数量。
    ridge: float = 1e-3            # 岭回归正则化强度，用于稳定相关因子的权重。
    min_improvement: float = 1e-6  # 新组合的平均每日 IC 必须超过旧组合至少这个幅度，才允许更新。

    def __post_init__(self) -> None:
        """
        @brief 检查协同因子池容量和筛选阈值。
        """
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int) or self.capacity < 1:
            raise ValueError("pool capacity must be a positive integer")
        for name in ("ridge", "min_improvement"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.ridge == 0:
            raise ValueError("ridge must be positive to stabilize correlated factors")

"""一次候选因子试算方案；创建方案不会直接更新组合池"""
@dataclass(frozen=True)
class PoolProposal:
    version: int       # 生成方案时组合池的版本，提交时用于检查方案是否过期
    candidate: Alpha   # 本次尝试加入的候选因子。
    alphas: tuple[Alpha, ...]  # 试算方案中的因子成员及对应权重。
    weights: tuple[float, ...]
    baseline: PoolMetrics      # 试算前的组合指标，以及试算方案的指标。
    metrics: PoolMetrics       # 是否满足接纳条件，以及接纳或拒绝的原因。
    accepted: bool             # 所属组合池的身份标记，不参与展示和相等比较。
    reason: str
    owner: object = field(repr=False, compare=False)

    @property
    def improvement(self) -> float:
        """
        @brief 试算方案相对于原组合的平均每日 IC 改善量
        """
        return self.metrics.mean_ic - self.baseline.mean_ic


class SynergisticAlphaPool:
    """
    筛选并拟合因子线性组合。

    使用带岭正则化的平方误差拟合权重，
    使用实际平均每日 Pearson IC 判断是否接纳方案。

    所有拟合与接纳决策只使用 calculator 提供的训练样本。
    本类接收 GA 产生的候选因子，不修改 GA 的父代适应度。
    被拒绝的方案不会改变当前组合成员、权重和指标。
    """

    def __init__(self, calculator: VnpyAlphaCalculator, config: PoolConfig | None = None) -> None:
        """
        @brief 初始化协同因子池及当前组合状态。

        @param calculator (VnpyAlphaCalculator)
        @param config (PoolConfig | None)
        """
        self.calculator, self.config = calculator, config or PoolConfig()

        # 初始组合池为空，成员与权重按位置一一对应
        self.alphas: tuple[Alpha, ...] = ()
        self.weights: tuple[float, ...] = ()

        # 用全零组合分数计算初始指标。
        # 零向量相关性等特殊情况由 calculator.metrics 处理
        self.metrics = calculator.metrics(np.zeros_like(calculator.target))
        self.version = 0
        self.history: list[dict] = []
        # 每个池子拥有独立身份，防止提交其他池子的方案
        self._owner = object()

    """在固定训练样本上，为指定的一组因子拟合权重并计算指标"""
    def _fit(self, alphas: tuple[Alpha, ...]) -> tuple[tuple[float, ...], PoolMetrics]:

        """
        @brief 为候选组成的因子池拟合组合权重。

        @param alphas (tuple[Alpha, ...])
        """
        # 每个因子产生一列样本值，按列拼成矩阵 X。
        # 若有 N 条样本、K 个因子，则 X 的形状为 (N, K)。
        # 样本对齐、标准化与有效性检查由 calculator 负责。
        x = np.column_stack([self.calculator.evaluate_alpha(alpha) for alpha in alphas])
        # 构造岭回归正规方程中的 XᵀX / D，D 为训练日期数。
        matrix = x.T @ x / self.calculator.days

        # 构造 Xᵀy / D，y 为 calculator 提供的训练目标。
        # 这里是求解方程的右侧向量，并非最终组合的平均每日 IC。
        target_ic = x.T @ self.calculator.target / self.calculator.days
        # 求解：
        # (XᵀX / D + ridge * I)w = Xᵀy / D
        #
        # 对应目标为：
        # 最小化 ||Xw - y||² / D + ridge * ||w||²。
        #
        # 权重允许为负数，也没有权重之和必须为 1 的约束
        weights = np.linalg.solve(matrix + self.config.ridge * np.eye(len(alphas)), target_ic)
        return tuple(float(w) for w in weights), self.calculator.metrics(x @ weights)

    def propose(self, alpha: Alpha) -> PoolProposal:
        """
        @brief 尝试加入候选因子，返回试算方案，不直接修改当前组合

        @param alpha (Alpha)
        """

        # 根据表达树生成指纹，检查与现有成员是否结构重复。
        key = tree_fingerprint(alpha.parse())
        if any(tree_fingerprint(item.parse()) == key for item in self.alphas):
            return PoolProposal(self.version, alpha, self.alphas, self.weights,
                                self.metrics, self.metrics, False, "duplicate expression", self._owner)

        # 不同公式不能与现有成员使用相同名称。
        if any(item.name == alpha.name for item in self.alphas):
            raise ValueError("candidate name conflicts with an existing pool member")

        # 临时加入候选因子，并重新拟合所有成员的权重。
        alphas = (*self.alphas, alpha)
        weights, metrics = self._fit(alphas)

        # 超过容量时，按拟合权重的绝对值淘汰一个因子
        if len(alphas) > self.config.capacity:
            removed = int(np.argmin(np.abs(weights)))
            if removed == len(alphas) - 1:
                return PoolProposal(self.version, alpha, self.alphas, self.weights,
                                    self.metrics, self.metrics, False, "candidate pruned at capacity", self._owner)
            alphas = tuple(item for i, item in enumerate(alphas) if i != removed)
            # The exported weights must be fitted to the retained subset.
            weights, metrics = self._fit(alphas)
        accepted = metrics.mean_ic - self.metrics.mean_ic > self.config.min_improvement
        return PoolProposal(
            self.version, alpha, alphas, weights, self.metrics, metrics, accepted,
            "improved training pool IC" if accepted else "no sufficient training pool IC improvement", self._owner,
        )

    def commit(self, proposal: PoolProposal) -> None:
        """
        @brief 正式提交已通过接纳判断的方案，更新组合池。

        @param proposal (PoolProposal)
        """
        if proposal.owner is not self._owner or proposal.version != self.version:
            raise ValueError("proposal belongs to another pool or a stale pool version")
        if not proposal.accepted:
            raise ValueError("cannot commit a rejected proposal")
        # 同步替换因子成员、权重及组合指标
        self.alphas, self.weights, self.metrics = proposal.alphas, proposal.weights, proposal.metrics
        self.version += 1

    def try_add(self, alpha: Alpha) -> dict:
        """
        @brief 尝试加入因子，自动提交通过的方案，并记录本次结果

        @param alpha (Alpha)
        """
        before = self.metrics.mean_ic

        # 保存候选身份和尝试前的版本
        # 注意：这里的 parse 在下面的 try 之外，解析异常会直接抛出
        record = {"name": alpha.name, "formula": alpha.formula,
                  "fingerprint": tree_fingerprint(alpha.parse()), "pool_version_before": self.version}
        try:
            proposal = self.propose(alpha)
            if proposal.accepted:
                self.commit(proposal)
            record.update(accepted=proposal.accepted, reason=proposal.reason, proposed_ic=proposal.metrics.mean_ic, improvement=proposal.improvement)
        except (ArithmeticError, ValueError, TypeError, KeyError, np.linalg.LinAlgError, pl.exceptions.PolarsError) as exc:
            record.update(accepted=False, reason=f"{type(exc).__name__}: {exc}", proposed_ic=None, improvement=None)
        record.update(pool_version_after=self.version, pool_ic_before=before, pool_ic_after=self.metrics.mean_ic, pool_size=len(self.alphas))
        self.history.append(record)
        return dict(record)

    def to_dict(self) -> dict:
        """
        @brief 将当前池的公式、权重和样本信息整理为快照字典。
        """
        return {
            "schema_version": 1, "mode": "ga_candidate_pool_selection",
            "inference_ready": bool(self.alphas),
            "scope": "frozen daily factor combination; sample-out-of-training effectiveness not verified",
            "config": asdict(self.config), "version": self.version,
            "sample": self.calculator.sample_metadata(),
            "metrics": self.metrics.as_dict(),
            "alphas": [
                {"name": alpha.name, "formula": alpha.formula,
                 "fingerprint": tree_fingerprint(alpha.parse()), "weight": weight}
                for alpha, weight in zip(self.alphas, self.weights, strict=True)
            ],
            "updates": [dict(item) for item in self.history],
        }
