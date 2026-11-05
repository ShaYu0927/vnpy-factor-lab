from typing import cast

import numpy as np
import polars as pl
import lightgbm as lgb
import matplotlib.pyplot as plt

from vnpy.alpha.dataset.dataset_template import AlphaDataset
from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.model.model_features import training_features
from vnpy.alpha.model.model_reweighter import Reweighter, validate_weights


class LgbModel(AlphaModel):
    """LightGBM ensemble learning algorithm"""

    def __init__(
        self,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        num_boost_round: int = 1000,
        early_stopping_rounds: int = 50,
        log_evaluation_period: int = 1,
        seed: int | None = None
    ):
        """
        Parameters
        ----------
        learning_rate : float
            Learning rate
        num_leaves : int
            Number of leaf nodes
        num_boost_round : int
            Maximum number of training rounds
        early_stopping_rounds : int
            Number of rounds for early stopping
        log_evaluation_period : int
            Interval rounds for printing training logs
        seed : int | None
            Random seed
        """
        self.params: dict = {
            "objective": "mse",
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "seed": seed
        }

        self.num_boost_round: int = num_boost_round
        self.early_stopping_rounds: int = early_stopping_rounds
        self.log_evaluation_period: int = log_evaluation_period

        self.model: lgb.Booster | None = None
        self.feature_names: list[str] = []
        if early_stopping_rounds < 0:
            raise ValueError("early_stopping_rounds must be non-negative")

    def _prepare_data(self, dataset: AlphaDataset, reweighter: Reweighter | None = None) -> list[lgb.Dataset]:
        """
        Prepare data for training and validation

        Parameters
        ----------
        dataset : AlphaDataset
            The dataset containing features and labels

        Returns
        -------
        list[lgb.Dataset]
            List of LightGBM datasets for training and validation
        """
        ds: list[lgb.Dataset] = []

        # Process training and validation separately
        segments = [Segment.TRAIN, Segment.VALID] if self.early_stopping_rounds else [Segment.TRAIN]
        for segment in segments:
            # Get data for learning
            df: pl.DataFrame = dataset.fetch_learn(segment)
            df = df.sort(["datetime", "vt_symbol"])

            # Convert to numpy arrays
            if df.is_empty():
                raise ValueError(f"{segment.name.lower()} data must not be empty")
            if segment == Segment.TRAIN:
                self.feature_names = training_features(dataset, df, reweighter)
            data = df.select(self.feature_names).to_pandas()
            label = np.array(df["label"])

            # Add training data
            weight = (validate_weights(reweighter(df), df.height)
                      if reweighter is not None and segment == Segment.TRAIN else None)
            ds.append(lgb.Dataset(data, label=label, weight=weight))

        return ds

    def fit(self, dataset: AlphaDataset, reweighter: Reweighter | None = None) -> None:
        """
        Fit the model using the dataset

        Parameters
        ----------
        dataset : AlphaDataset
            The dataset containing features and labels

        Returns
        -------
        None
        """
        # Prepare task data
        ds: list[lgb.Dataset] = self._prepare_data(dataset, reweighter)

        # Execute model training
        self.model = lgb.train(
            self.params,
            ds[0],
            num_boost_round=self.num_boost_round,
            valid_sets=ds if self.early_stopping_rounds else None,
            valid_names=["train", "valid"] if self.early_stopping_rounds else None,
            callbacks=[
                *([lgb.early_stopping(self.early_stopping_rounds)] if self.early_stopping_rounds else []),
                lgb.log_evaluation(self.log_evaluation_period),
            ],
        )

    def predict(self, dataset: AlphaDataset, segment: Segment) -> np.ndarray:
        """
        Make predictions using the trained model

        Parameters
        ----------
        dataset : AlphaDataset
            The dataset containing features
        segment : Segment
            The segment to make predictions on

        Returns
        -------
        np.ndarray
            Prediction results

        Raises
        ------
        ValueError
            If the model has not been fitted yet
        """
        # Check if model exists
        if self.model is None:
            raise ValueError("model is not fitted yet!")

        # Get data for inference
        df: pl.DataFrame = dataset.fetch_infer(segment)
        df = df.sort(["datetime", "vt_symbol"])

        # Convert to numpy array
        data: np.ndarray = df.select(self.feature_names).to_numpy()

        # Return prediction results
        result: np.ndarray = cast(np.ndarray, self.model.predict(data))
        return result

    def training_info(self) -> dict:
        return {
            "model_class": type(self).__name__,
            "parameters": {**self.params, "num_boost_round": self.num_boost_round,
                           "early_stopping_rounds": self.early_stopping_rounds,
                           "log_evaluation_period": self.log_evaluation_period},
            "feature_names": self.feature_names,
            "fitted": self.model is not None,
            "best_iteration": (self.model.best_iteration or None) if self.model is not None else None,
            "trained_iterations": self.model.current_iteration() if self.model is not None else None,
            "training_mode": "early_stopping" if self.early_stopping_rounds else "fixed_rounds",
        }

    def detail(self) -> None:
        """
        Display model details with feature importance plots

        Generates two plots showing feature importance based on
        'split' and 'gain' metrics.

        Returns
        -------
        None
        """
        if not self.model:
            return

        for importance_type in ["split", "gain"]:
            ax: plt.Axes = lgb.plot_importance(
                self.model,
                max_num_features=50,
                importance_type=importance_type,
                figsize=(10, 20)
            )
            ax.set_title(f"Feature Importance ({importance_type})")
