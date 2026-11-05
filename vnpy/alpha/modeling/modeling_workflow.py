from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections.abc import Sequence

import numpy as np
import polars as pl

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.models.linear.linear_regression import LinearRegressionModel
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.model.model_reweighter import Reweighter

from .modeling_artifact import ModelArtifact
from .modeling_dataset import (
    ChronologicalSplitter,
    DatasetSplit,
    ForwardReturnDatasetBuilder,
    FrameDataset,
)
from .modeling_evaluation import RegressionEvaluator
from .modeling_factor_selection import AlphaFactorSelector, FactorSelectionResult
from .modeling_preprocessing import StandardFeaturePipeline
from .modeling_schema import FactorObservation, ModelPrediction, RegressionMetrics
from .modeling_evaluation import PredictionEvaluation, evaluate_predictions
from .modeling_backtesting import (
    RankingBacktestConfig,
    RankingBacktestResult,
    backtest_ranking,
)


@dataclass(slots=True)
class TrainingResult:
    """保存一次训练的模型、数据划分、评价和预测结果。"""
    artifact: ModelArtifact  # 训练完成后的模型产物，包含模型对象、参数配置、特征信息等，可用于后续预测
    split: DatasetSplit  # 数据集划分结果，包含训练集、验证集、测试集，记录模型训练使用的数据范围
    metrics: RegressionMetrics  # 模型评估指标，例如 MSE、RMSE、R² 等，用于衡量预测效果
    predictions: list[
        ModelPrediction
    ]  # 最新日期的预测结果，按预测值从高到低排序
    factor_selection: FactorSelectionResult | None = (
        None  # 可选因子筛选结果；未配置筛选器时为 None
    )
    evaluations: dict[str, PredictionEvaluation] = field(default_factory=dict)  # 验证集和测试集评价
    prediction_frames: dict[str, pl.DataFrame] = field(default_factory=dict)  # 分段预测及测试信号
    backtest: RankingBacktestResult | None = None  # 可选的排序策略回测结果


class AlphaModelWorkflow:
    """组织因子数据准备、模型训练、评价和最新预测排序。"""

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
        backtest_config: RankingBacktestConfig | None = None,
        quantiles: int = 5,
        min_assets: int = 5,
    ) -> None:
        # 因子列作为模型特征；数据构建器根据行情生成前瞻收益标签。
        self.feature_names = tuple(feature_names)
        self.builder = ForwardReturnDatasetBuilder(
            self.feature_names,
            horizon,
            entry_offset,
        )
        self.splitter = splitter or ChronologicalSplitter()
        self.preprocessor = StandardFeaturePipeline(
            self.feature_names, enabled=standardize
        )
        self.model = model or LinearRegressionModel()
        self.evaluator = RegressionEvaluator()
        self.horizon = horizon
        self.entry_offset = entry_offset
        self.factor_selector = factor_selector
        self.reweighter = reweighter
        self.backtest_config = backtest_config
        if backtest_config is not None and backtest_config.entry_offset != entry_offset:
            raise ValueError("label and backtest entry_offset must agree")
        self.quantiles = quantiles
        self.min_assets = min_assets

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

    def run_frames(
        self,
        factors: pl.DataFrame,
        market: pl.DataFrame,
        *,
        factor_train_end: str | None = None,
    ) -> TrainingResult:
        """使用因子表和行情表构建样本、训练模型并生成预测。

        预处理和模型拟合使用训练集；验证集可用于早停，测试集在拟合后评价。
        调用方需要保证因子具有因果性，且筛选过程没有使用验证集或测试集反馈。
        """
        if (
            market["datetime"].n_unique()
            != market.select(pl.col("datetime").dt.date()).n_unique()
        ):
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
            self.preprocessor = StandardFeaturePipeline(
                selected_features,
                enabled=self.preprocessor.enabled,
            )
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
        self.preprocessor.fit(raw_split.train)
        split = DatasetSplit(
            self.preprocessor.transform(raw_split.train),
            self.preprocessor.transform(raw_split.valid),
            self.preprocessor.transform(raw_split.test),
            raw_split.metadata,
        )
        # 拟合时只传入空测试集，避免模型实现意外使用测试数据。
        dataset = FrameDataset(split.train, split.valid, split.test.head(0), selected_features)
        if self.reweighter is None:
            # 没有样本权重时，兼容只实现 fit(dataset) 的第三方模型。
            self.model.fit(dataset)  # type: ignore[arg-type]
        else:
            self.model.fit(dataset, self.reweighter)  # type: ignore[arg-type]
        # 拟合结束后恢复测试集，分别生成验证集和测试集预测及评价。
        dataset = FrameDataset(split.train, split.valid, split.test, selected_features)
        frames, evaluations = {}, {}
        for name, segment, frame in (
            ("valid", Segment.VALID, split.valid),
            ("test", Segment.TEST, split.test),
        ):
            values = self._predict(dataset, segment, frame.height)
            frames[name] = frame.select("datetime", "vt_symbol", "label").with_columns(
                pl.Series("prediction", values)
            )
            evaluations[name] = evaluate_predictions(
                frames[name], quantiles=self.quantiles, min_assets=self.min_assets
            )
        metrics = self.evaluator.evaluate(
            split.test["label"].to_numpy(), frames["test"]["prediction"].to_numpy()
        )
        # 将模型、特征顺序和预处理器打包，供保存和后续预测使用。
        artifact = ModelArtifact(
            model=self.model,
            preprocessor=self.preprocessor,
            feature_names=selected_features,
            label_horizon=self.horizon,
        )
        artifact.metadata["label_entry_offset"] = self.entry_offset
        artifact.metadata["time_split"] = split.metadata
        artifact.metadata["preprocessing_fit"] = "train only"
        artifact.metadata["factor_train_end_exclusive"] = factor_train_end
        artifact.metadata["training_info"] = self.model.training_info()
        inference = (
            factors.select("datetime", "vt_symbol", *selected_features)
            .filter(
                pl.all_horizontal(
                    [pl.col(name).is_finite() for name in selected_features]
                )
            )
            .sort(["datetime", "vt_symbol"])
        )
        # 保留测试区间末尾没有未来收益标签的行，用于生成回测信号。
        test_start = next(
            day for day in sessions if day.isoformat() == split.metadata["test_start"]
        )
        test_inference = inference.filter(pl.col("datetime") >= test_start)
        frames["test_signals"] = self._infer(test_inference, artifact)
        # 对最新日期的有效因子生成预测，并按预测值降序排名。
        latest_date = factors["datetime"].max()
        latest = self._infer(
            inference.filter(pl.col("datetime") == latest_date), artifact
        )
        latest = latest.sort(["prediction", "vt_symbol"], descending=[True, False])
        predictions = [
            ModelPrediction(
                day.date() if isinstance(day, datetime) else day,
                symbol,
                float(value),
                rank,
            )
            for rank, (day, symbol, value) in enumerate(latest.iter_rows(), 1)
        ]
        # 只有提供回测配置时才执行排序策略回测。
        backtest = (
            backtest_ranking(market, frames["test_signals"], self.backtest_config)
            if self.backtest_config
            else None
        )
        return TrainingResult(
            artifact,
            split,
            metrics,
            predictions,
            factor_selection,
            evaluations,
            frames,
            backtest,
        )

    def _infer(self, frame: pl.DataFrame, artifact: ModelArtifact) -> pl.DataFrame:
        """使用模型产物中的预处理器和模型，对因子表生成预测。"""
        return artifact.predict_frame(frame)

    def _predict(
        self, dataset: FrameDataset, segment: Segment, count: int
    ) -> np.ndarray:
        """检查模型是否为每一行返回一个有限预测值。"""
        values = np.asarray(self.model.predict(dataset, segment), dtype=float)
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(
                "model must return one finite prediction per row in date/symbol order"
            )
        return values
