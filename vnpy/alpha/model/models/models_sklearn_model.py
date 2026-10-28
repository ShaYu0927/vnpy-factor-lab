"""Adapt sklearn regressors to the existing AlphaModel interface."""

import numpy as np

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel


class SklearnModel(AlphaModel):
    def __init__(self, estimator):
        self.model = estimator
        self.feature_names = []

    def fit(self, dataset):
        train = dataset.fetch_learn(Segment.TRAIN)
        self.feature_names = train.columns[2:-1]
        self.model.fit(
            train.select(self.feature_names).to_numpy(), train["label"].to_numpy()
        )

    def predict(self, dataset, segment):
        frame = dataset.fetch_infer(segment).sort(["datetime", "vt_symbol"])
        return np.asarray(
            self.model.predict(frame.select(self.feature_names).to_numpy())
        )
