"""Window order, temporal isolation and PyTorch integration."""

import json

import numpy as np
import polars as pl
import pytest

from modeling_data import model_frames
from vnpy.alpha.modeling.modeling_artifact import ModelArtifact
from vnpy.alpha.modeling.modeling_experiment import run_experiment
from vnpy.alpha.modeling.modeling_sequence import factor_windows


def test_windows_follow_shared_sessions_and_preserve_feature_order():
    """
    @brief 验证因子窗口遵循共享交易日历及配置列顺序。
    """
    factors, market = model_frames()
    names = ["factor_2", "factor_1"]
    result = factor_windows(factors.reverse(), market, names, 3)
    assert result.height == 118 * 12
    stock = factors.filter(pl.col("vt_symbol") == "SHSE.600000")
    assert result["datetime"][0] == stock["datetime"][2]
    np.testing.assert_allclose(result.row(0)[2:], stock.select(names).head(3).to_numpy().ravel())
    assert result["datetime"][-1] == stock["datetime"][-1]
    missing = (pl.col("vt_symbol") == "SHSE.600000") & (pl.col("datetime") == stock["datetime"][5])
    sparse = factor_windows(factors.filter(~missing), market.filter(~missing), names, 3)
    assert sparse.height == result.height - 3
    assert sparse.filter(pl.col("vt_symbol") == "SHSE.600000")["datetime"][3] == stock["datetime"][8]


def test_no_future_values_or_cross_stock_carry():
    """
    @brief 验证窗口避免取用未来数据或其他股票的数据。
    """
    factors, market = model_frames()
    names = ["factor_1", "factor_2"]
    before = factor_windows(factors, market, names)
    assert before.width == 2 + 20 * 2
    cutoff = market["datetime"].max()
    changed = factors.with_columns(
        pl.when(pl.col("datetime") == cutoff).then(float("nan")).otherwise(pl.col("factor_1")).alias("factor_1")
    )
    assert factor_windows(changed, market, names).equals(before.filter(pl.col("datetime") < cutoff))
    with pytest.raises(ValueError, match="window_size"):
        factor_windows(factors, market, names, 0)


def test_transformer_experiment_roundtrip(tmp_path):
    """
    @brief 验证 Transformer 可训练、保存、重新加载并复现预测。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    pytest.importorskip("torch")
    factors, market = model_frames()
    factors.write_parquet(tmp_path / "f.parquet")
    market.write_parquet(tmp_path / "m.parquet")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({
        "market": {"file": "m.parquet"}, "factors": {"file": "f.parquet"},
        "model": {"name": "transformer", "parameters": {
            "window_size": 3, "width": 8, "heads": 2, "epochs": 1,
        }},
    }), encoding="utf-8")
    output = run_experiment(config, output_root=tmp_path)
    artifact = ModelArtifact.load(output / "model.pkl")
    info = artifact.metadata["training_info"]
    assert info["best_epoch"] == 1 and np.isfinite(info["valid_mse"])
    assert info["input_size"] == 2
    windows = factor_windows(factors, market, ["factor_1", "factor_2"], 3).tail(12)
    predictions = artifact.predict_frame(windows)
    assert predictions["prediction"].is_finite().all()
    assert predictions.height == 12
    assert ModelArtifact.load(output / "model.pkl").predict_frame(windows).equals(predictions)
