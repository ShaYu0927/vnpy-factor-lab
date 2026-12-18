from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any
import polars as pl

from vnpy.alpha.model.model_factory import create_model
from .modeling_dataset import ChronologicalSplitter
from .modeling_artifact import ModelArtifact

from .modeling_schema import FactorObservation
from .modeling_factor_selection import AlphaFactorSelector
from .modeling_workflow import AlphaModelWorkflow


@dataclass(slots=True)
class ModelTrainingResult:
    training_samples: int
    test_samples: int
    selected_features: tuple[str, ...]
    artifact: ModelArtifact


@dataclass(frozen=True, slots=True)
class ModelTrainingRequest:
    """Typed input of a model-training service.

    This is deliberately independent of EngineEvent.  A Python implementation
    or a future pybind11-backed C++ implementation can implement the same
    virtual interface without depending on the event engine.
    """

    observations: Sequence[FactorObservation]
    feature_names: tuple[str, ...]
    horizon: int = 5
    model_output: str | None = None
    signal_output: str | None = None
    evaluate_factors: bool = False
    min_abs_ic: float = 0.02
    min_abs_ic_ir: float = 0.20
    model_name: str = "transformer"
    model_parameters: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """
        @brief 规范化并检查模型训练请求中的参数。
        """
        if not self.observations:
            raise ValueError("model training observations must not be empty")
        if not all(isinstance(item, FactorObservation) for item in self.observations):
            raise TypeError("model training observations contain invalid items")
        if not self.feature_names or not all(self.feature_names):
            raise ValueError("model training feature_names must not be empty")
        if self.horizon <= 0:
            raise ValueError("model training horizon must be greater than zero")
        if self.signal_output is not None:
            raise ValueError("signal_output is not available in the training-only workflow")


class ModelTrainingService(ABC):
    """Polymorphic model-training boundary (C++ pure-virtual equivalent)."""

    @abstractmethod
    def train(self, request: ModelTrainingRequest | FrameTrainingRequest) -> Any:
        """
        @brief Train a model and return an implementation-specific result.

        @param request (ModelTrainingRequest | FrameTrainingRequest)
        """
        raise NotImplementedError


class DefaultModelTrainingService(ModelTrainingService):
    """Run the canonical alpha modeling workflow."""

    def train(self, request: ModelTrainingRequest | FrameTrainingRequest) -> Any:
        """
        @brief 执行请求指定的模型训练并返回训练产物。

        @param request (ModelTrainingRequest | FrameTrainingRequest)
        """
        if isinstance(request, FrameTrainingRequest):
            return train_frame_request(request)
        selector = None
        if request.evaluate_factors:
            selector = AlphaFactorSelector(
                min_abs_rank_ic=request.min_abs_ic,
                min_abs_rank_ic_ir=request.min_abs_ic_ir,
            )
        result = AlphaModelWorkflow(
            request.feature_names,
            request.horizon,
            model=create_model(request.model_name, **(request.model_parameters or {})),
            factor_selector=selector,
        ).run(request.observations)
        if request.model_output:
            result.artifact.save(request.model_output)
        return ModelTrainingResult(
            training_samples=result.split.train.height,
            test_samples=result.split.test.height,
            selected_features=result.artifact.metadata["daily_features"],
            artifact=result.artifact,
        )


def training_request_from_event(data: dict[str, Any]) -> ModelTrainingRequest:
    """
    @brief 从模型事件载荷组装训练请求。

    @param data (dict[str, Any])
    """
    observations = data.get("observations")
    feature_names = data.get("feature_names")
    if not isinstance(observations, (list, tuple)):
        raise TypeError("model training observations must be a sequence")
    if not isinstance(feature_names, (list, tuple)):
        raise TypeError("model training feature_names must be a sequence")
    return ModelTrainingRequest(
        observations=observations,
        feature_names=tuple(feature_names),
        horizon=int(data.get("horizon", 5)),
        model_output=data.get("model_output"),
        signal_output=data.get("signal_output"),
        evaluate_factors=bool(data.get("evaluate_factors", False)),
        min_abs_ic=float(data.get("min_abs_ic", 0.02)),
        min_abs_ic_ir=float(data.get("min_abs_ic_ir", 0.20)),
        model_name=data.get("model_name", "transformer"),
        model_parameters=data.get("model_parameters"),
    )


@dataclass(frozen=True, slots=True)
class FrameTrainingRequest:
    """Batch factor and market data passed across the model event boundary."""

    factors: pl.DataFrame
    market: pl.DataFrame
    feature_names: tuple[str, ...]
    config: dict[str, Any]
    factor_train_end: str | None = None


def frame_training_request_from_event(data: dict[str, Any]) -> FrameTrainingRequest:
    """
    @brief 从因子批次事件载荷读取表格及训练参数。

    @param data (dict[str, Any])
    """
    factors, market = data.get("factors"), data.get("market")
    features, config = data.get("feature_names"), data.get("config", {})
    if not isinstance(factors, pl.DataFrame) or not isinstance(market, pl.DataFrame):
        raise TypeError("factors and market must be Polars DataFrames")
    if not isinstance(config, dict):
        raise TypeError("modeling config must be an object")
    if features is None:
        features = config.get("feature_names")
    if features is None:
        features = [name for name in factors.columns if name not in {"datetime", "vt_symbol"}]
    if not isinstance(features, (tuple, list)) or not features or not all(isinstance(x, str) and x for x in features):
        raise ValueError("feature_names must be a nonempty sequence of names")
    return FrameTrainingRequest(factors, market, tuple(features), config, data.get("factor_train_end"))


def train_frame_request(request: FrameTrainingRequest):
    """
    @brief 根据训练请求构建模型工作流，并使用因子表和行情表执行。

    @param request (FrameTrainingRequest)
    """

    # 获取本次请求的完整配置。
    raw = request.config

    # 读取模型配置，复制参数字典，避免后续补充参数时修改原字典。
    model_config = raw.get("model", {})
    parameters = dict(model_config.get("parameters", {}))

    # 获取模型名称，未配置时默认使用多因子 Transformer。
    name = model_config.get("name", "transformer")

    # 读取收益标签配置：预测跨度默认 5，入场偏移默认 1。
    label = raw.get("label", {})
    horizon, offset = label.get("horizon", 5), label.get("entry_offset", 1)

    # 构建模型工作流，统一组织特征、标签、模型和数据集切分配置。
    workflow = AlphaModelWorkflow(
        request.feature_names,                  # 输入模型的因子列名及顺序
        horizon,                                # 收益标签的预测跨度
        model=create_model(name, **parameters), # 根据名称和参数创建模型
        entry_offset=offset,                    # 相对因子时点的入场偏移量
        standardize=raw.get("standardize", True),# 是否启用标准化，默认开启
        splitter=ChronologicalSplitter(
            **raw.get("split", {})              # 按时间顺序切分数据集的配置
        ),
    )

    # 将因子表、行情表和因子训练截止时间交给工作流，返回执行结果。
    return workflow.run_frames(
        request.factors,
        request.market,
        factor_train_end=request.factor_train_end,
    )
