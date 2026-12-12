import numpy as np
import pytest
from sklearn.linear_model import Ridge
from datetime import datetime, timedelta
import polars as pl

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.model.model_reweighter import ColumnReweighter
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.model.models.ridge_custom.ridge import CustomRidge
from vnpy.alpha.modeling.modeling_dataset import FrameDataset


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("weighted", [True, False])
def test_custom_ridge_matches_sklearn(fit_intercept, weighted):
    X = np.array([[1, 2], [2, 4], [3, 5], [4, 8]], dtype=float)
    y = np.array([2, 3, 7, 8], dtype=float)
    weights = np.array([1, 0, 2, 3], dtype=float) if weighted else None
    custom = CustomRidge(alpha=0.5, fit_intercept=fit_intercept).fit(X, y, weights)
    reference = Ridge(alpha=0.5, fit_intercept=fit_intercept).fit(X, y, sample_weight=weights)
    np.testing.assert_allclose(custom.predict(X), reference.predict(X), rtol=1e-10, atol=1e-10)


def test_project_model_uses_declared_features_and_weights():
    frame = pl.DataFrame({
        "datetime": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(6)],
        "vt_symbol": ["A"] * 6,
        "factor": [1., 2., 3., 4., 5., 6.],
        "label": [2., 4., 6., 40., 10., 12.],
        "weight": [1., 1., 1., 0., 1., 1.],
    })
    data = FrameDataset(frame[:4], frame[4:5], frame[5:], ["factor"])
    model = create_model("ridge_custom", alpha=0.5)
    assert isinstance(model, AlphaModel)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(data, Segment.TEST)
    model.fit(data, ColumnReweighter("weight"))
    reference = Ridge(alpha=0.5).fit([[1.], [2.], [3.], [4.]], [2., 4., 6., 40.],
                                     sample_weight=[1., 1., 1., 0.])
    np.testing.assert_allclose(model.predict(data, Segment.TEST), reference.predict([[6.]]))
    assert model.training_info()["feature_names"] == ["factor"]
    assert model.training_info()["fitted"]
