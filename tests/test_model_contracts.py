"""Model contracts for feature identity, weighting and fixed-round refits."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.model.model_reweighter import ColumnReweighter
from vnpy.alpha.modeling.modeling_dataset import FrameDataset


def frames():
    frame = pl.DataFrame({
        "datetime": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(12)],
        "vt_symbol": ["A"] * 12,
        "factor_a": list(map(float, range(12))),
        "factor_b": [float(i % 3) for i in range(12)],
        "label": [float(i * 2 + i % 3) for i in range(12)],
        "importance": [1.0] * 12,
        "_label_end_datetime": [datetime(2024, 2, 1)] * 12,
    })
    return FrameDataset(frame[:8], frame[8:10], frame[10:], ["factor_a", "factor_b"])


@pytest.mark.parametrize("name", ["linear", "lasso", "ridge", "random_forest", "lightgbm"])
def test_models_use_declared_features_and_support_weights(name):
    options = {"random_forest": {"n_estimators": 3, "random_state": 42},
               "lightgbm": {"num_boost_round": 3, "early_stopping_rounds": 2,
                            "log_evaluation_period": 0, "seed": 42}}
    dataset = frames()
    model = create_model(name, **options.get(name, {}))
    model.fit(dataset, ColumnReweighter("importance"))
    original = model.predict(dataset, Segment.TEST)
    reordered = dataset.fetch_infer(Segment.TEST).select(
        "importance", "factor_b", "vt_symbol", "label", "datetime", "factor_a", "_label_end_datetime"
    )
    changed = FrameDataset(dataset.frames[Segment.TRAIN], dataset.frames[Segment.VALID], reordered,
                           ["factor_a", "factor_b"])
    np.testing.assert_allclose(original, model.predict(changed, Segment.TEST))
    info = model.training_info()
    assert info["feature_names"] == ["factor_a", "factor_b"]
    assert info["fitted"]
    bad = dataset.frames[Segment.TRAIN].with_columns(pl.lit(-1.0).alias("importance"))
    with pytest.raises(ValueError, match="non-negative"):
        create_model(name, **options.get(name, {})).fit(
            FrameDataset(bad, dataset.frames[Segment.VALID], reordered, ["factor_a", "factor_b"]),
            ColumnReweighter("importance"),
        )


def test_lightgbm_fixed_rounds_do_not_require_validation_data():
    data = frames()
    train = pl.concat([data.frames[Segment.TRAIN], data.frames[Segment.VALID]])
    empty = train.head(0)
    model = create_model("lightgbm", num_boost_round=3, early_stopping_rounds=0,
                         log_evaluation_period=0, seed=42)
    model.fit(FrameDataset(train, empty, data.frames[Segment.TEST], ["factor_a", "factor_b"]))
    assert model.training_info()["training_mode"] == "fixed_rounds"
    assert model.model.current_iteration() <= 3
    assert len(model.predict(data, Segment.TEST)) == 2


@pytest.mark.parametrize("name", ["linear", "lasso", "ridge"])
def test_sample_weights_change_fit(name):
    data = frames()
    train = data.frames[Segment.TRAIN].with_columns(
        pl.when(pl.col("factor_a") == 7).then(100.0).otherwise(pl.col("label")).alias("label"),
        pl.when(pl.col("factor_a") == 7).then(0.0).otherwise(1.0).alias("importance"),
    )
    weighted_data = FrameDataset(train, data.frames[Segment.VALID], data.frames[Segment.TEST],
                                 ["factor_a", "factor_b"])
    weighted, unweighted = create_model(name), create_model(name)
    weighted.fit(weighted_data, ColumnReweighter("importance"))
    unweighted.fit(weighted_data)
    assert not np.allclose(weighted.predict(weighted_data, Segment.TEST),
                           unweighted.predict(weighted_data, Segment.TEST))
