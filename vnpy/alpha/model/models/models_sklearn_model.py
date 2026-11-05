"""Adapt sklearn regressors to the existing AlphaModel interface."""

import numpy as np

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.model.model_reweighter import Reweighter, validate_weights
from vnpy.alpha.model.model_features import training_features


class SklearnModel(AlphaModel):
    def __init__(self, estimator):
        self.model = estimator
        self.feature_names = []

    def fit(self, dataset, reweighter: Reweighter | None = None):
        train = dataset.fetch_learn(Segment.TRAIN).sort(["datetime", "vt_symbol"])
        self.feature_names = training_features(dataset, train, reweighter)
        weights = None if reweighter is None else validate_weights(reweighter(train), train.height)
        self.model.fit(
            train.select(self.feature_names).to_numpy(), train["label"].to_numpy(),
            sample_weight=weights,
        )

    def predict(self, dataset, segment):
        frame = dataset.fetch_infer(segment).sort(["datetime", "vt_symbol"])
        return np.asarray(
            self.model.predict(frame.select(self.feature_names).to_numpy())
        )

    def training_info(self) -> dict:
        return {"model_class": type(self).__name__, "estimator": type(self.model).__name__,
                "parameters": self.model.get_params(deep=False), "feature_names": self.feature_names,
                "fitted": bool(self.feature_names)}
