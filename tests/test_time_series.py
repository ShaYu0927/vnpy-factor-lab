from datetime import datetime, timedelta
from functools import partial

import numpy as np
import pandas as pd
import polars as pl
import pytest

from vnpy.alpha.dataset.dataset_time_series import OHLCVA, TimeSeriesDataset, WindowSpec
from vnpy.alpha.model import TimeSeriesModel, TrainableTimeSeriesModel
from vnpy.alpha.model.model_factory import create_time_series_model
from vnpy.alpha.modeling import ForecastArtifact, TimeSeriesWorkflow


def bars(n=100):
    return pl.DataFrame({
        "datetime": [datetime(2025, 1, 1) + timedelta(days=i) for i in range(n)],
        "vt_symbol": ["TEST"] * n,
        **{field: np.arange(n, dtype=float) + i + 1 for i, field in enumerate(OHLCVA)},
    })


def test_ordered_windows_and_purging():
    data = TimeSeriesDataset(bars().reverse(), WindowSpec(5, 3))
    train = data.windows(0, 70)
    valid = data.windows(70, 85)
    assert train.inputs.history.shape == (63, 5, 6)
    assert train.targets.shape == (63, 3, 6)
    assert train.inputs.target_dates.max() < valid.inputs.target_dates.min()
    np.testing.assert_array_equal(valid.inputs.history[0, :, 0], [66, 67, 68, 69, 70])
    np.testing.assert_array_equal(valid.targets[0, :, 0], [71, 72, 73])
    with pytest.raises(ValueError, match="insufficient"):
        data.windows(0, 7)


def test_fit_cannot_access_test_labels_and_prediction_is_in_original_units():
    class Recorder(TrainableTimeSeriesModel):
        def fit(self, train, valid):
            assert train.targets.max() == 75
            assert valid.targets.max() == 90

        def predict(self, inputs):
            assert not hasattr(inputs, "targets")
            return inputs.history[:, -1:]

    result = TimeSeriesWorkflow(Recorder).run(bars())
    assert result.sample_counts == {"train": 10, "valid": 15, "test": 15}
    assert result.mae == dict.fromkeys(OHLCVA, 1.)
    assert result.predictions["as_of"][0] == bars()["datetime"][84]
    assert result.predictions["datetime"][0] == bars()["datetime"][85]


def test_round_trip_and_inference_without_future_values(tmp_path):
    frame = bars()
    workflow = TimeSeriesWorkflow(partial(create_time_series_model, "ridge"), WindowSpec(10, 2))
    result = workflow.run(frame)
    path = tmp_path / "forecast.pkl"
    result.artifact.save(path)
    loaded = ForecastArtifact.load(path)
    dates = frame["datetime"][85:87].to_list()
    actual = loaded.forecast(frame[75:85], dates)
    np.testing.assert_allclose(actual.select(OHLCVA).to_numpy(),
                               result.predictions.head(2).select(OHLCVA).to_numpy())
    assert actual["datetime"].to_list() == dates
    assert (actual["volume"] >= 0).all() and (actual["amount"] >= 0).all()
    for name in ("open", "close"):
        assert (actual["low"] <= actual[name]).all() and (actual[name] <= actual["high"]).all()
    assert actual["close_return"][1] == pytest.approx(actual["close"][1] / frame["close"][84] - 1)
    assert loaded.forecast(frame[75:85].with_columns(pl.lit(0).alias("volume")), dates)[
        "volume_change"
    ].null_count() == 2
    with pytest.raises(ValueError, match="future"):
        loaded.forecast(frame, dates)
    with pytest.raises(ValueError, match="precedes"):
        loaded.forecast(frame[:80], dates)
    with pytest.raises(ValueError, match="symbol"):
        loaded.forecast(frame[:85].with_columns(pl.lit("OTHER").alias("vt_symbol")), dates)


def test_kronos_adapter_preserves_dates_and_fields():
    class Predictor:
        def predict_batch(self, df_list, x_timestamp_list, y_timestamp_list, pred_len, verbose):
            assert pred_len == 1
            for df, x, y in zip(df_list, x_timestamp_list, y_timestamp_list, strict=True):
                assert tuple(df.columns) == OHLCVA
                assert len(x) == 60 and x.iloc[-1] < y.iloc[0]
            return [pd.DataFrame(df.tail(1).to_numpy(), columns=OHLCVA, index=y)
                    for df, y in zip(df_list, y_timestamp_list, strict=True)]

    factory = partial(create_time_series_model, "kronos", predictor=Predictor())
    result = TimeSeriesWorkflow(factory).run(bars())
    assert result.mae["volume"] == 1.0
    assert result.artifact.trained_through is None


@pytest.mark.parametrize("bad", [np.zeros((15, 6)), np.full((15, 1, 6), np.nan)])
def test_bad_outputs_rejected(bad):
    class BadModel(TimeSeriesModel):
        def predict(self, inputs):
            return bad
    with pytest.raises(ValueError, match="finite time series"):
        TimeSeriesWorkflow(BadModel).run(bars())


def test_invalid_inputs():
    with pytest.raises(ValueError, match="one symbol"):
        TimeSeriesDataset(pl.concat([bars(), bars().with_columns(pl.lit("B").alias("vt_symbol"))]))
    with pytest.raises(ValueError, match="amount"):
        TimeSeriesDataset(bars().drop("amount"))
    with pytest.raises(ValueError, match="finite"):
        TimeSeriesDataset(bars().with_columns(pl.lit(np.nan).alias("close")))
    with pytest.raises(ValueError, match="daily"):
        TimeSeriesDataset(pl.concat([bars(), bars(1).with_columns(pl.col("datetime") + timedelta(hours=1))]))
    with pytest.raises(ValueError, match="positive"):
        WindowSpec(True)
