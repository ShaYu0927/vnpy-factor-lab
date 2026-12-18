from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel

from .modeling_preprocessing import StandardFeaturePipeline


@dataclass(slots=True)
class ModelArtifact:
    """Persist the model and the exact inference contract together."""

    model: AlphaModel
    preprocessor: StandardFeaturePipeline
    feature_names: tuple[str, ...]
    label_horizon: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def predict_frame(self, factors: pl.DataFrame, *, market: pl.DataFrame | None = None) -> pl.DataFrame:
        """
        @brief Supply daily factors with their market calendar, or already prepared windows.

        @param factors (pl.DataFrame)
        @param market (pl.DataFrame | None)
        """
        from .modeling_dataset import FrameDataset
        from vnpy.alpha.alpha_domain import FactorFrame

        if market is not None and self.metadata.get("window_size") is not None:
            from .modeling_sequence import factor_windows

            factors = factor_windows(factors, market, self.metadata["daily_features"], self.metadata["window_size"])
        frame = FactorFrame(
            factors.select("datetime", "vt_symbol", *self.feature_names)
        ).frame
        if frame.filter(
            ~pl.all_horizontal(
                [pl.col(name).is_finite() for name in self.feature_names]
            )
        ).height:
            raise ValueError("inference features must be finite")
        if any(frame[name].null_count() for name in self.feature_names):
            raise ValueError("inference features must not be null")
        if frame.is_empty():
            return frame.select("datetime", "vt_symbol").with_columns(
                pl.lit(None, dtype=pl.Float64).alias("prediction")
            )
        frame = self.preprocessor.transform(frame).with_columns(
            pl.lit(None, dtype=pl.Float64).alias("label")
        )
        dataset = FrameDataset(frame.head(0), frame.head(0), frame, self.feature_names)
        values = np.asarray(self.model.predict(dataset, Segment.TEST), dtype=float)
        if values.shape != (frame.height,) or not np.isfinite(values).all():
            raise ValueError(
                "model must return one finite prediction per row in date/symbol order"
            )
        return frame.select("datetime", "vt_symbol").with_columns(
            pl.Series("prediction", values)
        )

    def save(self, path: str | Path) -> None:
        """
        @brief 写入训练完成的模型及关联预处理信息。

        @param path (str | Path)
        """
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path: str | Path) -> ModelArtifact:
        """
        @brief 读取训练产物并恢复用于预测的模型对象。

        @param path (str | Path)
        """
        with Path(path).expanduser().resolve().open("rb") as file:
            artifact = pickle.load(file)
        if not isinstance(artifact, cls):
            raise TypeError("model file does not contain a ModelArtifact")
        return artifact
