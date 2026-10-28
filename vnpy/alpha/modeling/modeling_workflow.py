from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from collections.abc import Sequence

import numpy as np
import polars as pl

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.models.models_linear_regression_model import LinearRegressionModel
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
    artifact: ModelArtifact  # 训练完成后的模型产物，包含模型对象、参数配置、特征信息等，可用于后续预测
    split: DatasetSplit  # 数据集划分结果，包含训练集、验证集、测试集，记录模型训练使用的数据范围
    metrics: RegressionMetrics  # 模型评估指标，例如 MSE、RMSE、R² 等，用于衡量预测效果
    predictions: list[
        ModelPrediction
    ]  # 模型在测试集或验证集上的预测结果，用于回测分析和误差评估
    factor_selection: FactorSelectionResult | None = (
        None  # 因子筛选结果，记录通过 Alphalens 过滤后的有效因子及对应评价指标
    )
    evaluations: dict[str, PredictionEvaluation] = field(default_factory=dict)
    prediction_frames: dict[str, pl.DataFrame] = field(default_factory=dict)
    backtest: RankingBacktestResult | None = None


class AlphaModelWorkflow:
    """Orchestrate preparation, training, evaluation, and latest ranking."""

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
        """Public entry: reuse effective factors with every AlphaModel implementation.

        Only train rows fit preprocessing and coefficients. Validation may guide
        early stopping; test rows are used only after fitting. Caller-supplied
        factors must be causal and selected without validation/test feedback.
        """
        if (
            market["datetime"].n_unique()
            != market.select(pl.col("datetime").dt.date()).n_unique()
        ):
            raise ValueError("model workflow requires one daily snapshot per date")
        labeled = self.builder.build_frames(factors, market)
        sessions = market["datetime"].unique().sort().to_list()
        raw_split = self.splitter.split(labeled, sessions=sessions)
        if factor_train_end is not None:
            trained_until = datetime.fromisoformat(factor_train_end)
            boundary = datetime.fromisoformat(raw_split.metadata["valid_start"])
            # Naive daily bars use exchange-local wall times.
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
        self.preprocessor.fit(raw_split.train)
        split = DatasetSplit(
            self.preprocessor.transform(raw_split.train),
            self.preprocessor.transform(raw_split.valid),
            self.preprocessor.transform(raw_split.test),
            raw_split.metadata,
        )
        # Fit implementations receive no test rows, even accidentally.
        dataset = FrameDataset(split.train, split.valid, split.test.head(0))
        if self.reweighter is None:
            # Preserve compatibility with existing third-party AlphaModel
            # implementations that still expose fit(dataset).
            self.model.fit(dataset)  # type: ignore[arg-type]
        else:
            self.model.fit(dataset, self.reweighter)  # type: ignore[arg-type]
        dataset = FrameDataset(split.train, split.valid, split.test)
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
        inference = (
            factors.select("datetime", "vt_symbol", *selected_features)
            .filter(
                pl.all_horizontal(
                    [pl.col(name).is_finite() for name in selected_features]
                )
            )
            .sort(["datetime", "vt_symbol"])
        )
        # Keep unlabeled test-tail rows for a backtest independent of future returns.
        test_start = next(
            day for day in sessions if day.isoformat() == split.metadata["test_start"]
        )
        test_inference = inference.filter(pl.col("datetime") >= test_start)
        frames["test_signals"] = self._infer(test_inference, artifact)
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
        return artifact.predict_frame(frame)

    def _predict(
        self, dataset: FrameDataset, segment: Segment, count: int
    ) -> np.ndarray:
        values = np.asarray(self.model.predict(dataset, segment), dtype=float)
        if values.shape != (count,) or not np.isfinite(values).all():
            raise ValueError(
                "model must return one finite prediction per row in date/symbol order"
            )
        return values
