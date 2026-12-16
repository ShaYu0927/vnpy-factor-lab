from importlib import import_module
from typing import TYPE_CHECKING, Any

from .modeling_alphalens_evaluator import AlphalensEvaluator, AlphalensReport
from .modeling_alpha_analysis import (
    AlphaAnalysisReport,
    AlphaAnalyzer,
    AlphaDatasetBuilder,
    AlphaMetric,
)
from .modeling_artifact import ModelArtifact
from .modeling_dataset import ChronologicalSplitter, DatasetSplit, ForwardReturnDatasetBuilder, FrameDataset
from .modeling_backtesting import RankingBacktestConfig, RankingBacktestResult, backtest_ranking
from .modeling_factor_selection import (
    AlphaFactorSelector,
    AlphalensFactorSelector,
    FactorSelectionMetric,
    FactorSelectionResult,
)
from .modeling_preprocessing import StandardFeaturePipeline
from .modeling_time_series import ForecastArtifact, ForecastResult, TimeSeriesWorkflow
from .modeling_schema import FactorObservation, ModelPrediction, RegressionMetrics
from .modeling_service import (
    DefaultModelTrainingService,
    ModelTrainingRequest,
    ModelTrainingResult,
    ModelTrainingService,
)
from .modeling_workflow import (
    AlphaModelWorkflow, FittedTrainingResult,
    TrainingConfig, TrainingResult,
)

if TYPE_CHECKING:
    from .modeling_evaluation import PredictionEvaluation, RegressionEvaluator, evaluate_predictions

__all__ = [
    "AlphalensEvaluator",
    "AlphalensReport",
    "AlphaAnalysisReport",
    "AlphaAnalyzer",
    "AlphaDatasetBuilder",
    "AlphaMetric",
    "AlphalensFactorSelector",
    "AlphaFactorSelector",
    "ChronologicalSplitter",
    "DatasetSplit",
    "FactorObservation",
    "FactorSelectionMetric",
    "FactorSelectionResult",
    "ForwardReturnDatasetBuilder",
    "ForecastArtifact",
    "ForecastResult",
    "TimeSeriesWorkflow",
    "FrameDataset",
    "AlphaModelWorkflow",
    "ModelArtifact",
    "ModelPrediction",
    "ModelTrainingRequest",
    "ModelTrainingService",
    "DefaultModelTrainingService",
    "ModelTrainingResult",
    "RegressionEvaluator",
    "RegressionMetrics",
    "StandardFeaturePipeline",
    "TrainingResult",
    "TrainingConfig",
    "FittedTrainingResult",
    "PredictionEvaluation",
    "evaluate_predictions",
    "RankingBacktestConfig",
    "RankingBacktestResult",
    "backtest_ranking",
]


def __getattr__(name: str) -> Any:
    """Load optional regression metrics when a caller uses their public API."""
    if name not in {"PredictionEvaluation", "RegressionEvaluator", "evaluate_predictions"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".modeling_evaluation", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
