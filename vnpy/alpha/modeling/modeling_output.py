"""训练结果持久化与按信号日期划分的预测表。"""

from datetime import datetime
import json
from pathlib import Path

import polars as pl

from .modeling_service import FrameTrainingRequest
from .modeling_workflow import FittedTrainingResult


def save_training(result: FittedTrainingResult, output: Path) -> Path:
    """
    @brief 将模型文件和样本日期边界写入运行目录。

    @param result (FittedTrainingResult)
    @param output (Path)
    """
    path = output / "model.pkl"
    result.artifact.save(path)
    (output / "split.json").write_text(
        json.dumps(result.split.metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def export_batch(result: FittedTrainingResult, request: FrameTrainingRequest, output: Path) -> tuple[dict, pl.DataFrame]:
    """
    @brief 导出批量预测表，并附上各行对应的数据段。

    @param result (FittedTrainingResult)
    @param request (FrameTrainingRequest)
    @param output (Path)
    """
    model_path = save_training(result, output)
    predictions = result.artifact.predict_frame(request.factors, market=request.market)
    split = result.split.metadata
    dtype = predictions.schema["datetime"]
    valid = pl.lit(datetime.fromisoformat(split["valid_start"])).cast(dtype)
    test = pl.lit(datetime.fromisoformat(split["test_start"])).cast(dtype)
    predictions = predictions.with_columns(
        pl.when(pl.col("datetime") < valid).then(pl.lit("train"))
        .when(pl.col("datetime") < test).then(pl.lit("valid"))
        .otherwise(pl.lit("test")).alias("segment")
    )
    prediction_path = output / "predictions.parquet"
    predictions.write_parquet(prediction_path)
    predictions.write_csv(output / "predictions.csv")
    return {
        "name": request.config.get("model", {}).get("name", "transformer"),
        "artifact": str(model_path),
        "training_samples": result.split.train.height,
        "test_samples": result.split.test.height,
        "predictions": str(prediction_path),
        "prediction_rows": predictions.height,
        "prediction_segment": "signal-date split; train predictions are in-sample; labels may be unavailable",
        "factor_train_end_exclusive": request.factor_train_end,
        "feature_names": request.feature_names,
        "training_info": result.artifact.metadata["training_info"],
    }, predictions
