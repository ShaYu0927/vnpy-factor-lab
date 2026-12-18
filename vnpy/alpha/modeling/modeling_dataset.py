from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections.abc import Sequence

import polars as pl

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.alpha_domain import FactorFrame, MarketFrame

from .modeling_schema import FactorObservation
from .modeling_alpha_analysis import AlphaDatasetBuilder


class FrameDataset:
    """Adapt prepared frames to the existing AlphaModel dataset interface."""

    def __init__(
        self, train: pl.DataFrame, valid: pl.DataFrame, test: pl.DataFrame,
        feature_names: Sequence[str] | None = None,
    ) -> None:
        """
        @brief 保存训练、验证及测试表和特征列顺序。

        @param train (pl.DataFrame)
        @param valid (pl.DataFrame)
        @param test (pl.DataFrame)
        @param feature_names (Sequence[str] | None)
        """
        self.feature_names = tuple(feature_names) if feature_names is not None else None
        self.frames: dict[Segment, pl.DataFrame] = {
            segment: frame.sort(["datetime", "vt_symbol"])
            for segment, frame in (
                (Segment.TRAIN, train),
                (Segment.VALID, valid),
                (Segment.TEST, test),
            )
        }

    def fetch_learn(self, segment: Segment) -> pl.DataFrame:
        """
        @brief 返回指定分段的学习数据。

        @param segment (Segment)
        """
        return self.frames[segment]

    def fetch_infer(self, segment: Segment) -> pl.DataFrame:
        """
        @brief 返回指定分段的推理数据。

        @param segment (Segment)
        """
        return self.frames[segment]


@dataclass(slots=True, frozen=True)
class DatasetSplit:
    train: pl.DataFrame  # 模型通过这部分历史数据学习因子与未来收益之间的关系
    valid: pl.DataFrame  # 用于调整模型参数、比较不同模型
    test: pl.DataFrame  # 测试集
    metadata: dict = field(default_factory=dict)


class ForwardReturnDatasetBuilder:
    """Compatibility adapter from observations to the canonical alpha dataset."""

    def __init__(
        self,
        feature_names: Sequence[str],
        horizon: int = 5,
        entry_offset: int = 1,
    ) -> None:
        """
        @brief 配置未来收益的入场延迟、持有长度及输入列。

        @param feature_names (Sequence[str])
        @param horizon (int)
        @param entry_offset (int)
        """
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be greater than zero")
        if not feature_names:
            raise ValueError("feature_names must not be empty")
        self.feature_names: tuple[str, ...] = tuple(feature_names)
        self.horizon: int = horizon
        self.entry_offset = entry_offset
        if (
            isinstance(entry_offset, bool)
            or not isinstance(entry_offset, int)
            or entry_offset < 1
        ):
            raise ValueError("close-based model research requires entry_offset >= 1")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature names must be unique")
        if set(self.feature_names) & {
            "datetime",
            "vt_symbol",
            "label",
            "prediction",
            "_label_entry_datetime",
            "_label_end_datetime",
        }:
            raise ValueError("feature names must not shadow modeling columns")
        if any(name.startswith("_label_") for name in self.feature_names):
            raise ValueError("_label_ is reserved for label metadata")

    # 根据因子观测数据构造模型训练 DataFrame
    def build(self, observations: Sequence[FactorObservation]) -> pl.DataFrame:
        """
        @brief 从逐条因子观测构建带收益标签的样本表。

        @param observations (Sequence[FactorObservation])
        """
        rows = [
            {
                "datetime": datetime.combine(item.trade_date, datetime.min.time()),
                "vt_symbol": item.symbol,
                "close": item.close,
                **item.features,
            }
            for item in observations
        ]
        if not rows:
            raise ValueError("observations must not be empty")
        frame = pl.DataFrame(rows)
        features = frame.select(["datetime", "vt_symbol", *self.feature_names])
        prices = frame.select(["datetime", "vt_symbol", "close"])
        return self.build_frames(features, prices)

    def build_frames(
        self, features: pl.DataFrame, prices: pl.DataFrame
    ) -> pl.DataFrame:
        """
        @brief Reuse existing factors; retain label endpoints for boundary purging.

        @param features (pl.DataFrame)
        @param prices (pl.DataFrame)
        """
        market = MarketFrame(prices)
        factors = FactorFrame(
            features.select("datetime", "vt_symbol", *self.feature_names)
        )
        factors.require_market_keys(market)
        return (
            AlphaDatasetBuilder(
                horizon=self.horizon,
                entry_offset=self.entry_offset,
            )
            .build(
                factors.frame,
                market.frame,
                feature_names=self.feature_names,
                include_label_dates=True,
            )
            .filter(
                pl.all_horizontal(
                    [pl.col(name).is_finite() for name in self.feature_names]
                )
            )
        )


class ChronologicalSplitter:
    """Split complete dates and purge boundary labels that look into the future."""

    def __init__(self, train_ratio: float = 0.6, valid_ratio: float = 0.2, purge_horizon: int = 0,) -> None:
        """
        @brief 配置按交易日划分数据段使用的比例和隔离长度。

        @param train_ratio (float)
        @param valid_ratio (float)
        @param purge_horizon (int)
        """
        import math

        if (
            any(
                isinstance(x, bool)
                or not isinstance(x, (int, float))
                or not math.isfinite(x)
                for x in (train_ratio, valid_ratio)
            )
            or train_ratio <= 0
            or valid_ratio <= 0
            or train_ratio + valid_ratio >= 1
        ):
            raise ValueError("split ratios must be positive and leave room for test data")
        if purge_horizon < 0:
            raise ValueError("purge_horizon must not be negative")
        self.train_ratio = train_ratio
        self.valid_ratio = valid_ratio
        self.purge_horizon = purge_horizon

    def boundaries(self, count: int) -> tuple[int, int]:
        """
        @brief First validation and test indices on the complete calendar.

        @param count (int)
        """
        if count < 3:
            raise ValueError("not enough labeled dates to split train/valid/test data")
        train_end = max(1, int(count * self.train_ratio))
        valid_end = min(count - 1, max(train_end + 1, int(count * (self.train_ratio + self.valid_ratio))))
        return train_end, valid_end

    def split(self, frame: pl.DataFrame, *, sessions: Sequence | None = None) -> DatasetSplit:
        """
        @brief 按日期分段并剔除标签跨越相邻边界的样本。

        @param frame (pl.DataFrame)
        @param sessions (Sequence | None)
        """
        # 获取所有交易日期，并按时间排序
        dates = (
            sorted(set(sessions))
            if sessions is not None
            else frame["datetime"].unique().sort().to_list()
        )
        train_end, valid_end = self.boundaries(len(dates))

        if "_label_end_datetime" in frame.columns:
            valid_start, test_start = dates[train_end], dates[valid_end]
            train = frame.filter(
                (pl.col("datetime") < valid_start)
                & (pl.col("_label_end_datetime") < valid_start)
            )
            valid = frame.filter(
                (pl.col("datetime") >= valid_start)
                & (pl.col("datetime") < test_start)
                & (pl.col("_label_end_datetime") < test_start)
            )
            test = frame.filter(pl.col("datetime") >= test_start)
            metadata = {
                "valid_start": valid_start.isoformat(),
                "test_start": test_start.isoformat(),
                "calendar_sessions": len(dates),
                "boundary": "signal and label exit must both precede the next segment",
                "purged_rows": frame.height - train.height - valid.height - test.height,
                "labeled_rows_before_purging": frame.height,
            }
            columns = [name for name in frame.columns if not name.startswith("_label_")]
            for name, segment in (("train", train), ("valid", valid), ("test", test)):
                if segment.is_empty():
                    raise ValueError(
                        f"{name} segment is empty after cleaning and label-boundary purging; provide more history"
                    )
                metadata[name] = {
                    "start": segment["datetime"].min().isoformat(),
                    "end": segment["datetime"].max().isoformat(),
                    "rows": segment.height,
                }
            return DatasetSplit(
                train.select(columns),
                valid.select(columns),
                test.select(columns),
                metadata,
            )
        if self.purge_horizon:
            usable_dates = len(dates) - 2 * self.purge_horizon
            if usable_dates < 3:
                raise ValueError("not enough labeled dates after purging train/valid/test boundaries")
            train_count = max(1, int(usable_dates * self.train_ratio))
            valid_count = max(1, int(usable_dates * self.valid_ratio))
            if train_count + valid_count >= usable_dates:
                valid_count = max(1, usable_dates - train_count - 1)

            valid_start = train_count + self.purge_horizon
            test_start = valid_start + valid_count + self.purge_horizon
            train = frame.filter(pl.col("datetime") <= dates[train_count - 1])
            valid = frame.filter(
                (pl.col("datetime") >= dates[valid_start])
                & (pl.col("datetime") <= dates[valid_start + valid_count - 1])
            )
            test = frame.filter(pl.col("datetime") >= dates[test_start])
        else:
            train = frame.filter(pl.col("datetime") <= dates[train_end - 1])
            valid = frame.filter(
                (pl.col("datetime") > dates[train_end - 1])
                & (pl.col("datetime") <= dates[valid_end - 1])
            )
            test = frame.filter(pl.col("datetime") > dates[valid_end - 1])
        return DatasetSplit(train, valid, test)
