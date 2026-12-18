"""Transformer input, factory and inference contracts."""

import pytest
import numpy as np

from modeling_data import model_frames
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.modeling import AlphaModelWorkflow, ModelArtifact, factor_windows
from vnpy.alpha.modeling.modeling_dataset import FrameDataset


def test_only_transformer_is_registered():
    """
    @brief 验证模型工厂注册的可用模型为 Transformer。
    """
    assert create_model().window_size == 20
    with pytest.raises(ValueError, match="only 'transformer'"):
        create_model("linear")
    with pytest.raises(ValueError, match="divisible"):
        create_model(width=7, heads=2)


def test_rejects_scrambled_lags():
    """
    @brief 验证拟合时拒绝错序的滞后因子列。
    """
    factors, market = model_frames()
    windows = factor_windows(factors, market, ["factor_1"], 3)
    data = FrameDataset(windows, windows, windows.head(0), windows.columns[2:][::-1])
    with pytest.raises(ValueError, match="ordered features"):
        create_model(window_size=3).fit(data)


def test_daily_inference_matches_explicit_windows(tmp_path):
    """
    @brief 验证从每日因子推理与从显式窗口推理一致。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    factors, market = model_frames()
    names = ["factor_2", "factor_1"]
    workflow = AlphaModelWorkflow(names, model=create_model(window_size=4, epochs=1))
    result = workflow.train_frames(factors, market)
    path = tmp_path / "transformer.pkl"
    result.artifact.save(path)
    restored = ModelArtifact.load(path)
    expected = result.artifact.predict_frame(factor_windows(factors, market, names, 4))
    actual = restored.predict_frame(factors.reverse(), market=market)
    assert actual.equals(expected)
    assert actual.height == 117 * 12
    assert np.isfinite(actual["prediction"].to_numpy()).all()
