from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from collections.abc import Callable, Sequence
from copy import deepcopy

import polars as pl

from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.model.model_reweighter import Reweighter

from .modeling_artifact import ModelArtifact
from .modeling_dataset import (
    ChronologicalSplitter,
    DatasetSplit,
    ForwardReturnDatasetBuilder,
    FrameDataset,
)
from .modeling_factor_selection import AlphaFactorSelector, FactorSelectionResult
from .modeling_preprocessing import StandardFeaturePipeline
from .modeling_schema import FactorObservation


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    horizon: int = 5
    entry_offset: int = 1
    standardize: bool = False
    factor_selector: AlphaFactorSelector | None = None
    reweighter: Reweighter | None = None
    splitter: ChronologicalSplitter | None = None


@dataclass(slots=True)
class FittedTrainingResult:
    """训练阶段的独立产物。"""
    artifact: ModelArtifact
    split: DatasetSplit
    factor_selection: FactorSelectionResult | None = None


TrainingResult = FittedTrainingResult


class AlphaModelWorkflow:
    """组织因子数据准备及模型训练。"""

    def __init__(
        self,
        feature_names: Sequence[str],
        horizon: int = 5,
        model: AlphaModel | None = None,
        standardize: bool = False,
        factor_selector: AlphaFactorSelector | None = None,
        reweighter: Reweighter | None = None,
        entry_offset: int = 1,
        splitter: ChronologicalSplitter | None = None,
        *,
        training_config: TrainingConfig | None = None,
        model_factory: Callable[[], AlphaModel] | None = None,
    ) -> None:
        if model is not None and model_factory is not None:
            raise ValueError("provide model or model_factory, not both")
        if training_config is not None:
            horizon = training_config.horizon
            entry_offset = training_config.entry_offset
            standardize = training_config.standardize
            factor_selector = training_config.factor_selector
            reweighter = training_config.reweighter
            splitter = training_config.splitter
        # 因子列作为模型特征；数据构建器根据行情生成前瞻收益标签。
        self.feature_names = tuple(feature_names)
        self.builder = ForwardReturnDatasetBuilder(self.feature_names, horizon, entry_offset,)
        self.splitter = splitter or ChronologicalSplitter()
        self.standardize = standardize
        self.model = model if model is not None else create_model("linear")
        self.model_factory = model_factory
        self.horizon = horizon
        self.entry_offset = entry_offset
        self.factor_selector = factor_selector
        self.reweighter = reweighter

    def run(self, observations: Sequence[FactorObservation]) -> TrainingResult:
        """将逐条因子观测转换成表，再交给统一的表格训练入口。"""
        if not observations:
            raise ValueError("observations must not be empty")
        frame = pl.DataFrame(
            [
                {
                    "datetime": datetime.combine(item.trade_date, datetime.min.time()),
                    "vt_symbol": item.symbol,
                    "close": item.close,
                    **item.features,
                }
                for item in observations
            ]
        )
        return self.run_frames(
            frame.select("datetime", "vt_symbol", *self.feature_names),
            frame.select("datetime", "vt_symbol", "close"),
        )

    def run_frames(self, factors: pl.DataFrame, market: pl.DataFrame, *, factor_train_end: str | None = None,) -> TrainingResult:
        """使用因子表和行情表构建样本并训练模型。

        预处理和模型拟合使用训练集；验证集可用于早停，测试集不会用于拟合。
        调用方需要保证因子具有因果性，且筛选过程没有使用验证集或测试集反馈。
        """
        return self.train_frames(factors, market, factor_train_end=factor_train_end)

    def train_frames(self, factors: pl.DataFrame, market: pl.DataFrame, *, factor_train_end: str | None = None) -> FittedTrainingResult:
        """Prepare data and fit an independent model and preprocessor."""
        if (market["datetime"].n_unique() != market.select(pl.col("datetime").dt.date()).n_unique()):
            raise ValueError("model workflow requires one daily snapshot per date")
        # 按日期和股票关联因子、行情及前瞻收益标签，再按交易日切分。
        # 切分器会剔除标签结束时间跨越下一数据集边界的样本。
        labeled = self.builder.build_frames(factors, market)
        sessions = market["datetime"].unique().sort().to_list()
        raw_split = self.splitter.split(labeled, sessions=sessions)
        if factor_train_end is not None:
            trained_until = datetime.fromisoformat(factor_train_end)
            boundary = datetime.fromisoformat(raw_split.metadata["valid_start"])
            # 无时区信息的日线时间按交易所当地时间处理。
            if boundary.tzinfo is None:
                trained_until = trained_until.replace(tzinfo=None)
            elif trained_until.tzinfo is None:
                trained_until = trained_until.replace(tzinfo=boundary.tzinfo)
            if trained_until > boundary:
                raise ValueError(
                    "factor selection used data beyond the model training boundary; regenerate the pool on training data or move the split"
                )
        factor_selection = None
        if self.factor_selector is not None:
            # 如配置了因子筛选器，只允许它查看训练集。
            factor_selection = self.factor_selector.select(
                raw_split.train,
                self.feature_names,
            )
            selected_features = factor_selection.selected_features
            selected_columns = [
                "datetime",
                "vt_symbol",
                *selected_features,
                "label",
            ]
            raw_split = DatasetSplit(
                raw_split.train.select(selected_columns),
                raw_split.valid.select(selected_columns),
                raw_split.test.select(selected_columns),
                raw_split.metadata,
            )
        else:
            selected_features = self.feature_names
        # 只用训练集拟合预处理参数，再用同一组参数转换三个数据集。
        preprocessor = StandardFeaturePipeline(selected_features, enabled=self.standardize)
        if self.model_factory is not None:
            model = self.model_factory()
        else:
            try:
                model = deepcopy(self.model)
            except Exception as exc:
                raise TypeError(
                    "model cannot be copied; provide model_factory to create a fresh model"
                ) from exc
        preprocessor.fit(raw_split.train)
        split = DatasetSplit(
            preprocessor.transform(raw_split.train),
            preprocessor.transform(raw_split.valid),
            preprocessor.transform(raw_split.test),
            raw_split.metadata,
        )
        # 拟合时只传入空测试集，避免模型实现意外使用测试数据。
        dataset = FrameDataset(split.train, split.valid, split.test.head(0), selected_features)
        if self.reweighter is None:
            # 没有样本权重时，兼容只实现 fit(dataset) 的第三方模型。
            model.fit(dataset)  # type: ignore[arg-type]
        else:
            model.fit(dataset, self.reweighter)  # type: ignore[arg-type]
        artifact = ModelArtifact(
            model=model,
            preprocessor=preprocessor,
            feature_names=selected_features,
            label_horizon=self.horizon,
        )
        artifact.metadata["label_entry_offset"] = self.entry_offset
        artifact.metadata["time_split"] = split.metadata
        artifact.metadata["preprocessing_fit"] = "train only"
        artifact.metadata["factor_train_end_exclusive"] = factor_train_end
        artifact.metadata["training_info"] = model.training_info()
        return FittedTrainingResult(artifact, split, factor_selection)

