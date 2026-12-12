"""Ridge regression implemented with NumPy for single-target prediction."""

import numpy as np

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_features import training_features
from vnpy.alpha.model.model_reweighter import Reweighter, validate_weights
from vnpy.alpha.model.model_template import AlphaModel


class CustomRidge:
    def __init__(self, alpha=1.0, fit_intercept=True):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.coef_ = None
        self.intercept_ = None

    def get_params(self, deep=True):
        return {"alpha": self.alpha, "fit_intercept": self.fit_intercept}

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or not X.shape[0] or not X.shape[1]:
            raise ValueError("X must be a non-empty two-dimensional array")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be one-dimensional and match X")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must be finite")
        weights = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if (weights.shape != (len(X),) or not np.isfinite(weights).all()
                or (weights < 0).any() or not weights.any()):
            raise ValueError("sample_weight must contain finite non-negative weights with at least one positive value")

        # Center with weighted means so the intercept is not penalized.
        x_mean = np.average(X, axis=0, weights=weights) if self.fit_intercept else np.zeros(X.shape[1])
        y_mean = np.average(y, weights=weights) if self.fit_intercept else 0.0
        X_centered, y_centered = X - x_mean, y - y_mean
        # Solve an augmented least-squares system without forming X.T @ X.
        root_weight = np.sqrt(weights)
        design = np.vstack((X_centered * root_weight[:, None], np.sqrt(self.alpha) * np.eye(X.shape[1])))
        target = np.concatenate((y_centered * root_weight, np.zeros(X.shape[1])))
        self.coef_ = np.linalg.lstsq(design, target, rcond=None)[0]
        self.intercept_ = y_mean - x_mean @ self.coef_
        return self

    def predict(self, X):
        if self.coef_ is None:
            raise RuntimeError("fit the model before prediction")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != len(self.coef_) or not np.isfinite(X).all():
            raise ValueError("X must be finite and have the same features as training")
        return X @ self.coef_ + self.intercept_


class CustomRidgeModel(AlphaModel):
    """Project model interface backed by the NumPy Ridge implementation."""

    def __init__(self, alpha=1.0, fit_intercept=True):
        self.model = CustomRidge(alpha=alpha, fit_intercept=fit_intercept)
        self.feature_names = []

    def fit(self, dataset, reweighter: Reweighter | None = None):
        train = dataset.fetch_learn(Segment.TRAIN).sort(["datetime", "vt_symbol"])
        feature_names = training_features(dataset, train, reweighter)
        weights = None if reweighter is None else validate_weights(reweighter(train), train.height)
        self.model.fit(train.select(feature_names).to_numpy(), train["label"].to_numpy(),
                       sample_weight=weights)
        self.feature_names = feature_names

    def predict(self, dataset, segment):
        if self.model.coef_ is None:
            raise ValueError("model is not fitted yet")
        frame = dataset.fetch_infer(segment).sort(["datetime", "vt_symbol"])
        return self.model.predict(frame.select(self.feature_names).to_numpy())

    def training_info(self):
        return {"model_class": type(self).__name__, "parameters": self.model.get_params(),
                "feature_names": self.feature_names, "fitted": self.model.coef_ is not None}
