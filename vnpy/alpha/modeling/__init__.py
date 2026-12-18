from importlib import import_module
from typing import TYPE_CHECKING, Any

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
from .modeling_sequence import factor_windows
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
    from .modeling_alphalens_evaluator import AlphalensEvaluator, AlphalensReport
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
    "FrameDataset",
    "factor_windows",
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
    """
    @brief Load reporting dependencies only when a caller requests them.

    @param name (str)
    """
    if name in {"AlphalensEvaluator", "AlphalensReport"}:
        module = ".modeling_alphalens_evaluator"
    elif name in {"PredictionEvaluation", "RegressionEvaluator", "evaluate_predictions"}:
        module = ".modeling_evaluation"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """
    @brief 列出建模包公开的名称供 dir 查询。
    """
    return sorted(set(globals()) | set(__all__))
