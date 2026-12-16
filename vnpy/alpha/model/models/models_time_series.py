"""Forecasting adapters. A model owns its input transforms and output units."""

import numpy as np
import pandas as pd

from vnpy.alpha.dataset.dataset_time_series import OHLCVA, ForecastInput, SequenceBatch, WindowSpec
from ..model_template import TimeSeriesModel, TrainableTimeSeriesModel


class WindowRidge(TrainableTimeSeriesModel):
    """Small multi-output baseline for exercising the full training workflow."""

    def __init__(self, spec: WindowSpec, alpha: float = 1.0) -> None:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        super().__init__(spec)
        self.estimator = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, train: SequenceBatch, valid: SequenceBatch) -> None:
        n = len(train.targets)
        targets = train.targets
        if self.spec.fields == OHLCVA:
            # Model multiplicative changes from the last close and log volume levels.
            close = train.inputs.history[:, -1:, 3:4]
            if (close <= 0).any() or (targets[:, :, :4] <= 0).any() or (targets[:, :, 4:] < 0).any():
                raise ValueError("ridge expects positive prices and non-negative volume and amount")
            targets = np.concatenate(
                [np.log(targets[:, :, :4] / close), np.log1p(targets[:, :, 4:])], axis=2
            )
        self.estimator.fit(train.inputs.history.reshape(n, -1), targets.reshape(n, -1))

    def predict(self, inputs: ForecastInput) -> np.ndarray:
        n = len(inputs.history)
        values = self.estimator.predict(inputs.history.reshape(n, -1))
        bars = values.reshape(n, self.spec.horizon, len(self.spec.fields))
        if self.spec.fields == OHLCVA:
            close = inputs.history[:, -1:, 3:4]
            if (close <= 0).any():
                raise ValueError("ridge expects a positive closing price")
            bars[:, :, :4] = close * np.exp(bars[:, :, :4])
            bars[:, :, 4:] = np.maximum(0, np.expm1(bars[:, :, 4:]))
            bars[:, :, 1] = bars[:, :, [0, 1, 3]].max(axis=2)
            bars[:, :, 2] = bars[:, :, [0, 2, 3]].min(axis=2)
        return bars


class KronosAdapter(TimeSeriesModel):
    """Wrap an initialized official KronosPredictor without importing Torch here."""

    def __init__(self, spec: WindowSpec, predictor) -> None:
        super().__init__(spec)
        if spec.fields != OHLCVA:
            raise ValueError("Kronos requires open, high, low, close, volume, amount in order")
        self.predictor = predictor

    def predict(self, inputs: ForecastInput) -> np.ndarray:
        # Kronos does its own window normalization and inverse transformation.
        dates = [pd.Series(pd.to_datetime(row)) for row in inputs.target_dates]
        outputs = self.predictor.predict_batch(
            df_list=[pd.DataFrame(row, columns=OHLCVA) for row in inputs.history],
            x_timestamp_list=[pd.Series(pd.to_datetime(row)) for row in inputs.history_dates],
            y_timestamp_list=dates,
            pred_len=self.spec.horizon,
            verbose=False,
        )
        values = []
        for frame, expected in zip(outputs, dates, strict=True):
            if not frame.index.equals(pd.DatetimeIndex(expected)):
                raise ValueError("Kronos returned misaligned target dates")
            values.append(frame.loc[:, list(OHLCVA)].to_numpy())
        return np.stack(values)
