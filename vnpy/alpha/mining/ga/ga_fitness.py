"""Training-only factor fitness and independent holdout scoring."""

from __future__ import annotations

import polars as pl

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_domain import MarketFrame
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.expression.expression_node import Node
from vnpy.alpha.alpha_sample_diagnostics import eligible_samples, with_history_counts
from vnpy.alpha.alpha_time_split import SessionSplit, TimeSplitConfig

from .ga_config import EvolutionConfig
from .ga_population import Fitness


def _label_frame(market: pl.DataFrame, config: EvolutionConfig, split: SessionSplit) -> pl.DataFrame:
    """
    @brief 构造未来收益率标签，并确定训练集与留出集的分界日期。

    收盘因子在 T 计算，按共享交易日历取 T+entry_offset 的收盘价入场，
    再经过 period 个交易日，以收盘价退出。
    某只股票缺少行情时，不会把它的下一条行情误当成下一个交易日。
    返回原始标签，包括无未来价格的行，用于记录样本损失。

    @param market (pl.DataFrame)
    @param config (EvolutionConfig)
    @param split (SessionSplit)
    """
    required = {"datetime", "vt_symbol", "close", "volume"}
    missing = required - set(market.columns)
    if missing:
        raise ValueError(f"market is missing columns: {', '.join(sorted(missing))}")
    keys = market.select("datetime", "vt_symbol")
    if any(keys.null_count().row(0)):
        raise ValueError("market keys must not be null")
    if keys.is_duplicated().any():
        raise ValueError("market contains duplicate datetime/vt_symbol rows")

    calendar = pl.DataFrame(
        {"datetime": market["datetime"].unique().sort()}
    ).with_row_index("session")
    if tuple(calendar["datetime"].to_list()) != split.sessions:
        raise ValueError("time split calendar does not match market data")
    if split.train_count < config.entry_offset + config.period + config.min_days:
        raise ValueError(
            "not enough sessions for the configured training and holdout periods"
        )
    entry = calendar.select(
        (pl.col("session") - config.entry_offset).alias("session"),
        pl.col("datetime").alias("entry_date"),
    )
    exit_dates = calendar.select(
        (pl.col("session") - config.entry_offset - config.period).alias("session"),
        pl.col("datetime").alias("exit_date"),
    )
    prices = market.select("datetime", "vt_symbol", "close", "volume")
    labels = (
        market.select("datetime", "vt_symbol")
        .join(calendar, on="datetime")
        .join(entry, on="session", how="left")
        .join(exit_dates, on="session", how="left")
        .join(
            prices.rename(
                {
                    "datetime": "entry_date",
                    "close": "entry_close",
                    "volume": "entry_volume",
                }
            ),
            on=["entry_date", "vt_symbol"],
            how="left",
        )
        .join(
            prices.rename(
                {
                    "datetime": "exit_date",
                    "close": "exit_close",
                    "volume": "exit_volume",
                }
            ),
            on=["exit_date", "vt_symbol"],
            how="left",
        )
        .with_columns((pl.col("exit_close") / pl.col("entry_close") - 1).alias("label"))
        .with_columns(
            pl.when(
                (pl.col("entry_close") > 0)
                & (pl.col("exit_close") > 0)
                & (pl.col("entry_volume") > 0)
                & (pl.col("exit_volume") > 0)
                & pl.col("entry_close").is_finite()
                & pl.col("exit_close").is_finite()
                & pl.col("label").is_finite()
            )
            .then(pl.col("label"))
            .otherwise(None)
            .alias("label")
        )
        .select("datetime", "vt_symbol", "entry_date", "exit_date", "label")
    )
    return labels


def _labels(
    market: pl.DataFrame, config: EvolutionConfig
) -> tuple[pl.DataFrame, object]:
    """
    @brief 按共享交易日历构建用于适应度评分的延迟入场收益标签。

    @param market (pl.DataFrame)
    @param config (EvolutionConfig)
    """
    panel = MarketFrame(market)
    split = panel.split(TimeSplitConfig(config.train_fraction))
    return _label_frame(panel.frame, config, split).filter(
        pl.col("label").is_finite()
    ), split.holdout_start


class FitnessEvaluator:
    """用有效收益标签行作覆盖率分母，按日计算 Rank IC 后汇总评分"""

    def __init__(
        self,
        market: pl.DataFrame,
        config: EvolutionConfig,
        *,
        split: SessionSplit | None = None,
    ) -> None:
        """
        @brief 准备候选评分所需的行情、日期边界和收益标签。

        @param market (pl.DataFrame)
        @param config (EvolutionConfig)
        @param split (SessionSplit | None)
        """
        panel = MarketFrame(market)
        self.market = panel.frame
        self.config = config
        self.split = split or panel.split(TimeSplitConfig(config.train_fraction))
        self.split_date = self.split.holdout_start
        self.raw_labels = _label_frame(self.market, config, self.split)
        self.labels = self.raw_labels.filter(pl.col("label").is_finite())
        self.history_counts = with_history_counts(self.market).select("datetime", "vt_symbol", "history_bars")
        self.training_market = self.market.filter(pl.col("datetime") < self.split_date)
        self.training_labels = self.labels.filter(pl.col("exit_date") < self.split_date)
        self.holdout_labels = self.labels.filter(pl.col("datetime") >= self.split_date)

    on_score = None

    def score(self, tree: Node, *, holdout: bool = False) -> Fitness:
        """
        @brief Score a formula and forward its calculated values to the optional archive.

        @param tree (Node)
        @param holdout (bool)
        """
        if self.on_score is None:
            return self._score(tree, holdout=holdout)
        values = None

        def collect(frame):
            """
            @brief 汇总有效截面的得分及样本诊断信息。

            @param frame (pl.DataFrame)
            """
            nonlocal values
            values = frame.select("datetime", "vt_symbol", "fitness")

        result = self._score(tree, holdout=holdout, collect=collect)
        self.on_score(tree, "holdout" if holdout else "train", result, values)
        return result

    def _score(self, tree: Node, *, holdout: bool, collect=None) -> Fitness:
        """
        @brief 评价一个因子表达式。

        训练阶段：使用平均 Rank IC 的绝对值评分，并确定因子方向。
        检验阶段：沿用训练阶段确定的方向，检查预测关系是否保持。

        @param tree (Node)
        @param holdout (bool)
        @param collect (Callable[[pl.DataFrame], None] | None)
        """
        
        # 用表达式树的节点数量衡量复杂度，节点越多，评分惩罚越大。
        complexity = sum(1 for _ in tree.walk())
        
        # 训练时只使用训练行情。
        # 检验时使用完整行情计算因子，使滚动窗口可以利用检验期之前的历史。
        market = self.market if holdout else self.training_market
        segment = "holdout" if holdout else "train"
        
        # 按信号日期选取对应区间的收益标签。
        # 标签所对应的具体买入时间、持有周期，由标签生成逻辑决定。
        labels = self.raw_labels.filter(
            pl.col("datetime") >= self.split_date
            if holdout
            else pl.col("datetime") < self.split_date,
        )
        try:
            # 将表达式树转换为公式，并注册为名叫 fitness 的临时因子。
            alpha = Alpha("fitness", tree.to_formula())
            alpha_engine = AlphaEngine([alpha])
            
            # 计算各个日期、各只股票的因子值。
            factors = alpha_engine.calculate(market)
            if collect is not None:
                collect(factors.filter(pl.col("datetime") >= self.split_date) if holdout else factors)
            
            # 以标签为基础，关联历史数据数量和因子值。
            # 使用左连接，保留缺少历史记录或因子值的标签行，
            # 交由后续样本筛选逻辑判断是否有效
            joined = (
                labels.join(
                    self.history_counts, on=["datetime", "vt_symbol"], how="left"
                )
                .join(
                    factors.select("datetime", "vt_symbol", "fitness"),
                    on=["datetime", "vt_symbol"],
                    how="left",
                )
                # 统一列名，供后续样本筛选和 IC 计算使用
                .rename({"datetime": "date", "vt_symbol": "asset", "fitness": "factor"})
            )
            
            # 筛选可用于评价的样本，并记录各阶段的样本数量。
            # 传入因子回看长度、每日最少股票数等约束。
            # 训练阶段还传入截止日期，供样本筛选逻辑约束标签范围。
            finite, sample_counts = eligible_samples(
                joined,
                input_days=len(self.split.dates_for(segment)),
                lookback=alpha_engine.min_bars,
                min_assets=self.config.min_assets,
                train_end=None if holdout else self.split_date,
            )
            
            # 覆盖率 = 能配对因子值与标签的样本数 / 符合标签条件的样本数。
            # 分母为零时返回 0，避免除零。
            denominator = sample_counts["label_eligible_rows"]
            coverage = (
                sample_counts["paired_rows"] / denominator if denominator else 0.0
            )
            
            # 计算每日横截面 Rank IC：
            # 1. 在同一天内，分别对因子值和未来收益排名。
            # 2. 计算两组排名的 Pearson 相关系数，即 Spearman 秩相关。
            # 3. 排除股票数量不足或 IC 无效的日期。
            daily = (
                finite.with_columns(
                    # 并列值使用平均名次
                    pl.col("factor").rank("average").over("date").alias("factor_rank"),
                    pl.col("label").rank("average").over("date").alias("return_rank"),
                )
                .group_by("date")
                .agg(
                    pl.len().alias("assets"),
                    pl.corr("factor_rank", "return_rank").alias("ic"),
                )
                .filter(
                    (pl.col("assets") >= self.config.min_assets)
                    & pl.col("ic").is_finite()
                )
            )
            days = daily.height
            
            # 汇总有效天数、平均 IC 和 IC 标准差。
            # 没有有效日期时，平均 IC 为空；不足两天时，不计算标准差。
            ic = daily["ic"].mean() if days else None
            ic_std = daily["ic"].std() if days > 1 else None
            # 用 |平均 IC| / IC 标准差衡量稳定性。
            # 平均 IC 相同时，日间波动越小，稳定性越高。
            # 加上一个很小的数，避免分母为零。
            stability = (
                abs(ic) / (ic_std + 1e-6)
                if ic is not None and ic_std is not None
                else None
            )
            direction = None
            if holdout:
                # 检验阶段必须沿用训练方向，不能根据检验结果重新选方向。
                # 不传 holdout，内层调用默认执行训练评分，不会无限递归。
                training = self.score(tree)
                
                # 训练计算失败时，直接返回该错误结果。
                if training.outcome == "calculation_error":
                    return training
                direction = training.direction
            elif ic is not None and days >= self.config.min_days and ic != 0:
                # 训练阶段：有效天数充足且平均 IC 非零时，确定使用方向。
                # +1：因子值越大，预期收益越高。
                # -1：因子值越小，预期收益越高。
                direction = 1 if ic > 0 else -1

            score = 0.0
            if ic is not None and days >= self.config.min_days:
                # 稳定性奖励设有上限，防止过大的稳定性数值主导评分。
                # stability 为空时，按 0 处理，不提供额外奖励。
                stability_bonus = 1 + self.config.stability_weight * min(
                    stability or 0.0, 1.0
                )
                # 复杂度成本：节点越多，分母越大，最终得分越低。
                complexity_cost = 1 + self.config.complexity_penalty * (complexity - 1)
                if holdout:
                    directed_ic = ic * direction if direction is not None else 0.0
                else:
                    directed_ic = abs(ic)
                # 最终适应度：
                # 预测能力 × 覆盖率 × 稳定性奖励 / 复杂度成本。
                score = directed_ic * coverage * stability_bonus / complexity_cost
                
            # 根据有效天数标记评价状态。
            outcome = (
                "scored" if days >= self.config.min_days else "insufficient_samples"
            )
            if outcome == "scored" and holdout and direction is None:
                outcome = "no_training_direction"
                
            # 返回适应度及诊断指标，供遗传选择、日志和结果分析使用。    
            return Fitness(
                float(score),
                float(ic) if ic is not None else None,
                days,
                coverage,
                ic_std=float(ic_std) if ic_std is not None else None,
                stability=float(stability) if stability is not None else None,
                complexity=complexity,
                outcome=outcome,
                direction=direction,
                sample_counts=sample_counts,
            )
        except (
            ArithmeticError,
            KeyError,
            TypeError,
            ValueError,
            pl.exceptions.PolarsError,
        ) as exc:
            return Fitness(
                0.0,
                None,
                0,
                0.0,
                f"{type(exc).__name__}: {exc}",
                complexity=complexity,
                outcome="calculation_error",
            )
