from abc import ABCMeta, abstractmethod
from typing import Any

import numpy as np

from vnpy.alpha.dataset.dataset_template import AlphaDataset
from vnpy.alpha.dataset.dataset_utility import Segment

from .model_reweighter import Reweighter
from .model_serializable import Serializable


class BaseModel(Serializable, metaclass=ABCMeta):
    """Base interface shared by all predictive models."""

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any) -> object:
        """
        @brief Make predictions with a fitted model.

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        raise NotImplementedError

    def __call__(self, *args: Any, **kwargs: Any) -> object:
        """
        @brief 通过调用模型对象执行预测。

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        return self.predict(*args, **kwargs)

    def training_info(self) -> dict[str, Any]:
        """
        @brief 返回基础模型类型等训练元信息。
        """
        return {"model_class": type(self).__name__}


class AlphaModel(BaseModel):
    """Template class for machine learning algorithms"""

    @abstractmethod
    def fit(self, dataset: AlphaDataset, reweighter: Reweighter | None = None,) -> None:
        """
        @brief Fit the model with dataset

        @param dataset (AlphaDataset)
        @param reweighter (Reweighter | None)
        """
        pass

    @abstractmethod
    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        """
        @brief Make predictions using the model

        @param dataset (AlphaDataset)
        @param segment (Segment)
        """
        pass

    def detail(self) -> Any:
        """
        @brief Output detailed information about the model
        """
        return

class FineTunableAlphaModel(AlphaModel):
    """Alpha model that can continue learning from a new dataset."""

    @abstractmethod
    def finetune(self, dataset: AlphaDataset, reweighter: Reweighter | None = None,) -> None:
        """
        @brief 定义可在新数据上继续拟合的接口。

        @param dataset (AlphaDataset)
        @param reweighter (Reweighter | None)
        """
        raise NotImplementedError
