"""Train, evaluate and serve forecasts for one symbol."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import polars as pl

from vnpy.alpha.dataset.dataset_time_series import OHLCVA, ForecastInput, TimeSeriesDataset, WindowSpec
from vnpy.alpha.model import Serializable, TimeSeriesModel, TrainableTimeSeriesModel
from .modeling_dataset import ChronologicalSplitter


@dataclass
class ForecastArtifact(Serializable):
    symbol: str
    model: TimeSeriesModel
    trained_through: date | datetime | None = None

    def forecast(self, history: pl.DataFrame, target_dates: Sequence[date | datetime]) -> pl.DataFrame:
        data = TimeSeriesDataset(history, self.model.spec)
        if data.symbol != self.symbol:
            raise ValueError(f"model expects symbol {self.symbol}")
        if self.trained_through is not None and data.dates[-1] < self.trained_through:
            raise ValueError("forecast origin precedes the fitted model")
        return self._predict(data.latest(target_dates))

    def _predict(self, inputs: ForecastInput) -> pl.DataFrame:
        spec = self.model.spec
        predictions = np.asarray(self.model.predict(inputs), dtype=float)
        shape = (len(inputs.history), spec.horizon, len(spec.fields))
        if predictions.shape != shape or not np.isfinite(predictions).all():
            raise ValueError(f"expected finite time series predictions with shape {shape}")
        result = pl.DataFrame({
            "vt_symbol": [self.symbol] * (shape[0] * shape[1]),
            "as_of": np.repeat(inputs.history_dates[:, -1], spec.horizon).tolist(),
            "datetime": inputs.target_dates.ravel().tolist(),
            **{name: predictions[:, :, i].ravel() for i, name in enumerate(spec.fields)},
        })
        if spec.fields == OHLCVA:
            for field, column in (("close", "close_return"), ("volume", "volume_change")):
                base = pl.Series(np.repeat(inputs.history[:, -1, spec.fields.index(field)], spec.horizon))
                result = result.with_columns(
                    pl.when(base > 0).then(pl.col(field) / base - 1.0).otherwise(None).alias(column)
                )
        return result


@dataclass
class ForecastResult:
    artifact: ForecastArtifact
    predictions: pl.DataFrame
    mae: dict[str, float]
    sample_counts: dict[str, int]


class TimeSeriesWorkflow:
    """Fit a fresh model and score rolling forecasts on held-out observations."""

    def __init__(
        self,
        factory: Callable[[WindowSpec], TimeSeriesModel],
        spec: WindowSpec = WindowSpec(),
        train_ratio: float = 0.7,
        valid_ratio: float = 0.15,
    ) -> None:
        self.factory = factory
        self.spec = spec
        self.splitter = ChronologicalSplitter(train_ratio, valid_ratio)

    def run(self, market: pl.DataFrame) -> ForecastResult:
        data = TimeSeriesDataset(market, self.spec)
        valid_start, test_start = self.splitter.boundaries(len(data.dates))
        train = data.windows(0, valid_start)
        valid = data.windows(valid_start, test_start)
        test = data.windows(test_start, len(data.dates))
        model = self.factory(self.spec)
        if model.spec != self.spec:
            raise ValueError("model and workflow window specifications differ")
        # The last validation label may affect early stopping or model selection.
        cutoff = None
        if isinstance(model, TrainableTimeSeriesModel):
            model.fit(train, valid)
            cutoff = data.dates[test_start - 1]
        artifact = ForecastArtifact(data.symbol, model, cutoff)
        predictions = artifact._predict(test.inputs)
        mae = {
            field: float(np.mean(np.abs(predictions[field].to_numpy() - test.targets[:, :, i].ravel())))
            for i, field in enumerate(self.spec.fields)
        }
        return ForecastResult(artifact, predictions, mae, {
            "train": len(train.targets), "valid": len(valid.targets), "test": len(test.targets),
        })
