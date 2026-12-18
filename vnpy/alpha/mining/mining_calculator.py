"""
@brief 在固定的训练截面上计算并评价协同池候选因子。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import date, datetime

import numpy as np
import polars as pl

from vnpy.alpha.alpha_domain import MarketFrame
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_normalization import POOL_NORMALIZATION, normalize_cross_section
from vnpy.alpha.alpha_sample_diagnostics import with_history_counts
from vnpy.alpha.mining.mining_schema import tree_fingerprint


@dataclass(frozen=True)
class PoolMetrics:
    """
    @brief 保存日均 IC、日均 Rank IC、每日 IC 的样本标准差、按天平均的平方误差和样本规模。
    """

    mean_ic: float
    mean_rank_ic: float
    ic_std: float
    squared_error: float
    days: int
    rows: int

    def as_dict(self) -> dict:
        """
        @brief 将协同池评价指标转换为字典。

        @return 以指标字段名为键的字典。
        """
        return asdict(self)


class VnpyAlphaCalculator:
    """
    @brief 在相同的训练日期和股票样本上评价每个候选公式。

    用标签的实际退出日期剔除跨越训练边界的样本，再应用统一的预热要求。
    任一训练行的因子值缺失或非有限，或任一日的因子截面为常量时，拒绝该候选。
    """

    def __init__(
        self, market: pl.DataFrame, labels: pl.DataFrame, *,
        train_end: date | datetime, warmup_bars: int = 1,
        min_assets: int = 10, min_days: int = 10, cache_size: int = 32,
    ) -> None:
        """
        @brief 筛选固定训练截面并生成归一化的目标收益向量。

        @param market (pl.DataFrame) 用于因子计算和统计历史长度的行情表。
        @param labels (pl.DataFrame) 标签表，包含 datetime、vt_symbol、exit_date 和 label。
        @param train_end (date | datetime) 训练结束边界，信号时间和标签退出日期都须早于该值。
        @param warmup_bars (int) 每个样本至少需要的历史行情条数。
        @param min_assets (int) 每个有效截面至少需要的股票数，最小为 2。
        @param min_days (int) 固定训练样本至少需要的有效截面数。
        @param cache_size (int) 最多缓存的归一化因子向量数。
        @return None。
        @throws ValueError 参数或标签无效，或有效训练截面不足。
        """
        for name, value in (("warmup_bars", warmup_bars), ("min_assets", min_assets),
                            ("min_days", min_days), ("cache_size", cache_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if min_assets < 2:
            raise ValueError("min_assets must be at least two")
        required = {"datetime", "vt_symbol", "exit_date", "label"}
        if required - set(labels.columns):
            raise ValueError("labels require datetime, vt_symbol, exit_date and label")
        keys = labels.select("datetime", "vt_symbol")
        if any(keys.null_count().row(0)) or keys.is_duplicated().any():
            raise ValueError("label keys must be unique and non-null")
        self.market = MarketFrame(market).frame.filter(pl.col("datetime") < train_end)
        self.train_end = train_end
        self.warmup_bars = warmup_bars
        self.min_assets = min_assets
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        history = with_history_counts(self.market).select("datetime", "vt_symbol", "history_bars")
        sample = (
            labels.filter(
                (pl.col("datetime") < train_end)
                & (pl.col("exit_date") < train_end)
                & (pl.col("exit_date") > pl.col("datetime"))
                & pl.col("label").is_finite()
            )
            .join(history, on=["datetime", "vt_symbol"], how="inner")
            .filter(pl.col("history_bars") >= warmup_bars)
        )
        usable = sample.group_by("datetime").agg(
            pl.len().alias("assets"), pl.col("label").n_unique().alias("unique_labels"),
        ).filter((pl.col("assets") >= min_assets) & (pl.col("unique_labels") > 1))
        self.sample = sample.join(usable.select("datetime"), on="datetime", how="inner").sort(
            "datetime", "vt_symbol",
        )
        self.days = usable.height
        if self.days < min_days:
            raise ValueError("not enough fixed training cross sections after warmup and label purging")
        counts = self.sample.group_by("datetime", maintain_order=True).len()["len"].to_numpy()
        ends = np.cumsum(counts)
        self.sections = tuple(slice(int(end - count), int(end)) for count, end in zip(counts, ends, strict=True))
        self.target = self.normalize(self.sample["label"].to_numpy())

    def normalize(self, values: np.ndarray) -> np.ndarray:
        """
        @brief 逐日对截面去均值并缩放至单位 L2 范数。

        @param values (np.ndarray) 与固定训练样本逐行对齐的一维有限数值数组。
        @return 保持原样本顺序的只读归一化数组。
        @throws ValueError 数组形状不匹配、包含非有限值或存在常量截面。
        """
        values = np.asarray(values, dtype=float)
        if values.shape != (self.sample.height,) or not np.isfinite(values).all():
            raise ValueError("factor must be finite on every fixed training row")
        result = np.empty_like(values)
        for section in self.sections:
            result[section] = normalize_cross_section(values[section])
        result.setflags(write=False)
        return result

    def evaluate_alpha(self, alpha: Alpha) -> np.ndarray:
        """
        @brief 计算候选因子，将结果对齐到固定训练样本，并按公式指纹缓存。

        @param alpha (Alpha) 待计算的因子定义。
        @return 按训练样本顺序排列的只读归一化因子向量。
        @throws ValueError 公式回看长度超过统一预热长度，或结果无法归一化。
        """
        key = tree_fingerprint(alpha.parse())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        # A reserved internal name keeps arbitrary Alpha names out of joins.
        engine = AlphaEngine([Alpha("pool_value", alpha.formula)])
        if engine.min_bars > self.warmup_bars:
            raise ValueError("factor lookback exceeds the fixed pool warmup")
        factors = engine.calculate(self.market).select("datetime", "vt_symbol", "pool_value")
        values = self.sample.select("datetime", "vt_symbol").join(
            factors, on=["datetime", "vt_symbol"], how="left", maintain_order="left",
        )["pool_value"].to_numpy()
        normalized = self.normalize(values)
        self._cache[key] = normalized
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return normalized

    def metrics(self, prediction: np.ndarray) -> PoolMetrics:
        """
        @brief 分日计算预测与目标的 IC 和 Rank IC，并汇总指标。

        @param prediction (np.ndarray) 与固定训练目标逐行对齐的有限预测值，可为组合因子得分。
        @return PoolMetrics，包含相关性统计、平方误差总和除以训练日数后的值及样本规模。
        @throws ValueError 预测数组形状与目标不匹配或含非有限值。
        """
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != self.target.shape or not np.isfinite(prediction).all():
            raise ValueError("prediction must be finite on the fixed training sample")
        ics, ranks = [], []
        for section in self.sections:
            z, y = prediction[section], self.target[section]
            z = z - z.mean()
            norm = float(np.linalg.norm(z))
            if norm <= 1e-12:
                # A zero prediction has no ranking information; keep the date.
                ics.append(0.0)
                ranks.append(0.0)
                continue
            ics.append(float(np.clip(z @ y / norm, -1, 1)))
            zr = pl.Series(z).rank("average").to_numpy()
            yr = pl.Series(y).rank("average").to_numpy()
            zr, yr = zr - zr.mean(), yr - yr.mean()
            denominator = float(np.linalg.norm(zr) * np.linalg.norm(yr))
            ranks.append(float(np.clip(zr @ yr / denominator, -1, 1)) if denominator else 0.0)
        error = prediction - self.target
        return PoolMetrics(
            float(np.mean(ics)), float(np.mean(ranks)),
            float(np.std(ics, ddof=1)) if self.days > 1 else 0.0,
            float(error @ error / self.days), self.days, self.sample.height,
        )

    def sample_metadata(self) -> dict:
        """
        @brief 汇总固定训练样本的边界、规模和筛选规则。

        @return 包含训练截止时间、信号日期范围、最晚标签退出日期、样本规模和归一化规则的字典。
        """
        return {
            "train_end_exclusive": self.train_end.isoformat(),
            "signal_start": self.sample["datetime"].min().isoformat(),
            "signal_end": self.sample["datetime"].max().isoformat(),
            "last_label_exit": self.sample["exit_date"].max().isoformat(),
            "warmup_bars": self.warmup_bars, "min_assets": self.min_assets,
            "days": self.days, "rows": self.sample.height,
            "assets": self.sample["vt_symbol"].n_unique(),
            "sample_policy": "fixed label-eligible training rows; reject incomplete or constant factors",
            "normalization": POOL_NORMALIZATION,
        }
