import numpy as np
import polars as pl
from dataclasses import dataclass
from sklearn.metrics import mean_squared_error, r2_score

from .modeling_alpha_analysis import AlphaAnalyzer
from .modeling_schema import RegressionMetrics


class RegressionEvaluator:
    """Evaluate predictions without coupling metrics to model training."""

    def evaluate(self, actual: np.ndarray, predicted: np.ndarray) -> RegressionMetrics:
        """
        @brief 比较回归预测与实际收益并计算误差指标。

        @param actual (np.ndarray)
        @param predicted (np.ndarray)
        """
        return RegressionMetrics(
            mse=float(mean_squared_error(actual, predicted)),
            r2=float(r2_score(actual, predicted)) if len(actual) >= 2 else float("nan"),
        )


@dataclass(frozen=True)
class PredictionEvaluation:
    metrics: dict
    daily_ic: pl.DataFrame
    group_returns: pl.DataFrame


def evaluate_predictions(
    predictions: pl.DataFrame,
    *,
    quantiles: int = 5,
    min_assets: int = 5,
) -> PredictionEvaluation:
    """
    @brief One evaluator for every model; group returns are label-horizon diagnostics.

    @param predictions (pl.DataFrame)
    @param quantiles (int)
    @param min_assets (int)
    """
    if quantiles < 2 or min_assets < 2:
        raise ValueError("quantiles and min_assets must be at least two")
    actual = predictions["label"].to_numpy()
    predicted = predictions["prediction"].to_numpy()
    if (
        not len(actual)
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("evaluation requires finite, nonempty labels and predictions")
    regression = RegressionEvaluator().evaluate(actual, predicted)
    analysis = AlphaAnalyzer(min_assets=min_assets).evaluate(
        predictions, ["prediction"]
    )
    metric = analysis.metrics[0]
    rows = []
    for (day,), frame in predictions.partition_by("datetime", as_dict=True).items():
        if (
            frame.height < max(min_assets, quantiles)
            or frame["prediction"].n_unique() < 2
        ):
            continue
        frame = frame.sort(["prediction", "vt_symbol"])
        # Ties use average ranks and are never split into artificial winner groups.
        groups = (
            (frame["prediction"].rank("average") - 1) * quantiles / frame.height
        ).floor().cast(pl.Int64) + 1
        grouped = (
            frame.with_columns(groups.alias("group"))
            .group_by("group")
            .agg(
                pl.col("label").mean().alias("mean_return"),
                pl.len().alias("assets"),
            )
        )
        for item in grouped.iter_rows(named=True):
            rows.append({"datetime": day, **item})
    schema = {
        "datetime": predictions.schema["datetime"],
        "group": pl.Int64,
        "mean_return": pl.Float64,
        "assets": pl.Int64,
    }
    return PredictionEvaluation(
        metrics={
            "mse": regression.mse,
            "rmse": float(np.sqrt(regression.mse)),
            "mae": float(np.abs(actual - predicted).mean()),
            "r2": regression.r2,
            "mean_ic": metric.mean_ic,
            "mean_rank_ic": metric.mean_rank_ic,
            "rank_ic_ir": metric.rank_ic_ir,
            "ic_days": metric.observations,
            "rows": len(actual),
        },
        daily_ic=analysis.daily,
        group_returns=pl.DataFrame(rows, schema=schema).sort(["datetime", "group"]),
    )
