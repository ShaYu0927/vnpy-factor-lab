"""Verify common model contracts, temporal isolation, ranking and fee accounting."""

from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from vnpy.alpha.dataset.dataset_utility import Segment
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.model.model_template import AlphaModel
from vnpy.alpha.modeling.modeling_artifact import ModelArtifact
from vnpy.alpha.modeling.modeling_backtesting import (
    RankingBacktestConfig,
    backtest_ranking,
)
from vnpy.alpha.modeling.modeling_dataset import (
    ForwardReturnDatasetBuilder,
)
from vnpy.alpha.modeling.modeling_evaluation import evaluate_predictions
from modeling_data import model_frames
from vnpy.alpha.modeling.modeling_experiment import run_experiment
from vnpy.alpha.modeling.modeling_workflow import AlphaModelWorkflow, TrainingConfig


def workflow(model=None, **kwargs):
    """
    @brief 构建测试用模型训练流程。

    @param model (AlphaModel | None)
    @param kwargs (Any) 可变关键字参数。
    """
    return AlphaModelWorkflow(
        ["factor_1", "factor_2"], horizon=2, model=model or create_model(epochs=1, window_size=3), standardize=True, **kwargs
    )


def test_shared_calendar_does_not_jump_missing_stock_endpoints():
    """
    @brief 验证缺少某个股票收益端点时不会跨过该日补算。
    """
    factors, market = model_frames()
    days = market["datetime"].unique().sort().to_list()
    missing = days[3]
    market = market.filter(
        ~((pl.col("datetime") == missing) & (pl.col("vt_symbol") == "SHSE.600000"))
    )
    factors = factors.join(
        market.select("datetime", "vt_symbol"), on=["datetime", "vt_symbol"]
    )
    labeled = ForwardReturnDatasetBuilder(["factor_1", "factor_2"], 2, 1).build_frames(
        factors, market
    )
    # Signal day 0 exits on missing day 3; signal day 2 enters there. Neither shifts ahead.
    for signal in (days[0], days[2]):
        assert labeled.filter(
            (pl.col("datetime") == signal) & (pl.col("vt_symbol") == "SHSE.600000")
        ).is_empty()
    sample = labeled.filter(
        (pl.col("datetime") == days[1]) & (pl.col("vt_symbol") == "SHSE.600000")
    ).row(0, named=True)
    assert sample["_label_entry_datetime"] == days[2]
    assert sample["_label_end_datetime"] == days[4]


def test_label_boundaries_and_preprocessor_fit_only_training():
    """
    @brief 验证收益标签遵守分段边界，且预处理只用训练段拟合。
    """
    factors, market = model_frames()
    common = workflow()
    labeled = common.builder.build_frames(factors, market)
    split = common.splitter.split(
        labeled, sessions=market["datetime"].unique().to_list()
    )
    valid_start = datetime.fromisoformat(split.metadata["valid_start"])
    test_start = datetime.fromisoformat(split.metadata["test_start"])
    raw_train = labeled.filter(
        pl.col("datetime").is_in(split.train["datetime"].unique().implode())
    )
    assert raw_train["_label_end_datetime"].max() < valid_start
    raw_valid = labeled.filter(
        pl.col("datetime").is_in(split.valid["datetime"].unique().implode())
    )
    assert raw_valid["_label_end_datetime"].max() < test_start
    result = common.run_frames(factors, market)
    assert result.artifact.preprocessor.means["lag0_factor_1"] == pytest.approx(
        split.train.filter(pl.col("datetime") >= result.split.train["datetime"].min())["factor_1"].mean()
    )
    changed = factors.with_columns(
        pl.when(pl.col("datetime") >= valid_start)
        .then(pl.col("factor_1") + 1e6)
        .otherwise(pl.col("factor_1"))
        .alias("factor_1")
    )
    rerun = workflow().run_frames(changed, market)
    assert result.artifact.preprocessor.means == rerun.artifact.preprocessor.means
    for key, weights in result.artifact.model.network.state_dict().items():
        np.testing.assert_allclose(weights.numpy(), rerun.artifact.model.network.state_dict()[key].numpy())
    assert not hasattr(result, "prediction_frames")


class CustomModel(AlphaModel):
    """Deliberately has no .model object: workflow must honor the public interface."""

    def fit(self, dataset):
        """
        @brief 实现测试模型的拟合接口。

        @param dataset (FrameDataset)
        """
        assert dataset.fetch_learn(Segment.TEST).is_empty()
        self.features = dataset.fetch_learn(Segment.TRAIN).columns[2:-1]

    def predict(self, dataset, segment):
        """
        @brief 生成可预期的测试模型预测值。

        @param dataset (FrameDataset)
        @param segment (Segment)
        """
        return dataset.fetch_infer(segment)[self.features[0]].to_numpy()


def test_custom_model_uses_public_predict_for_latest_and_history():
    """
    @brief 验证自定义模型通过公开推理接口生成最新及历史预测。
    """
    factors, market = model_frames()
    result = workflow(CustomModel()).run_frames(factors, market)
    latest = factors.filter(pl.col("datetime") == factors["datetime"].max())
    assert result.artifact.predict_frame(latest).height == 12


def test_repeated_training_keeps_previous_artifact_independent():
    """
    @brief 验证再次训练不会修改已经生成的模型产物。
    """
    factors, market = model_frames()
    common = workflow()
    first = common.train_frames(factors, market)
    before = first.artifact.predict_frame(factors, market=market)
    changed = factors.with_columns((pl.col("factor_1") * 3 + 7).alias("factor_1"))
    second = common.train_frames(changed, market)
    assert first.artifact.model is not second.artifact.model
    assert first.artifact.preprocessor is not second.artifact.preprocessor
    assert first.artifact.predict_frame(factors, market=market).equals(before)
    assert first.artifact.preprocessor.means != second.artifact.preprocessor.means


def test_training_only_and_grouped_configuration():
    """
    @brief 验证只运行拟合步骤并读取分组式配置。
    """
    factors, market = model_frames()
    common = AlphaModelWorkflow(
        ["factor_1", "factor_2"],
        training_config=TrainingConfig(horizon=2, standardize=True),
        model_factory=CustomModel,
    )
    training = common.train_frames(factors, market)
    assert training.split.train.height > 0
    assert not hasattr(training, "backtest")
    assert common.run_frames(factors, market).artifact.feature_names == training.artifact.feature_names


def test_pool_provenance_cannot_include_validation_or_test():
    """
    @brief 验证因子池的筛选历史不能覆盖验证段和测试段。
    """
    factors, market = model_frames()
    with pytest.raises(ValueError, match="factor selection used data"):
        workflow().run_frames(factors, market, factor_train_end="2026-01-01")
    # Do not round an intraday training boundary down to its date.
    with pytest.raises(ValueError, match="factor selection used data"):
        workflow().run_frames(factors, market, factor_train_end="2025-03-14T12:00:00")


def tiny_market():
    """
    @brief 生成用于边界和回测测试的小规模行情表。
    """
    days = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(4)]
    market = pl.DataFrame(
        {
            "datetime": days,
            "vt_symbol": ["A"] * 4,
            "close": [10.0, 20.0, 40.0, 60.0],
            "volume": [100.0] * 4,
        }
    )
    signal = (
        market.head(1)
        .select("datetime", "vt_symbol")
        .with_columns(pl.lit(1.0).alias("prediction"))
    )
    return market, signal


def test_backtest_lags_signal_and_reconciles_cash_costs_and_nav():
    """
    @brief 验证回测延迟处理信号，并正确核对费用、现金和净值。
    """
    market, signal = tiny_market()
    config = RankingBacktestConfig(
        top_k=1,
        rebalance_every=5,
        initial_cash=1000,
        buy_cost=0.01,
        sell_cost=0,
        slippage=0,
    )
    result = backtest_ranking(market, signal, config)
    quantity = 1000 / (20 * 1.01)
    assert result.trades["datetime"][0] == datetime(2025, 1, 2)
    assert result.trades["signal_datetime"][0] == datetime(2025, 1, 1)
    assert result.trades["quantity"][0] == pytest.approx(quantity)
    assert result.daily["nav"][0] == 1000
    assert result.daily["nav"][1] == pytest.approx(20 * quantity)
    assert result.daily["nav"][-1] == pytest.approx(60 * quantity)
    assert result.metrics["total_cost"] == pytest.approx(quantity * 20 * 0.01)
    assert result.daily["cash"].min() >= -1e-8
    free = backtest_ranking(market, signal, replace(config, buy_cost=0))
    assert free.daily["nav"][-1] == 3000  # Does not earn the signal-day 10 -> 20 move.


def test_backtest_keeps_blocked_buys_in_cash_and_rejects_missing_held_price():
    """
    @brief 验证买入受限时保留现金，并拒绝缺少持仓价格的估值。
    """
    market, signal = tiny_market()
    config = RankingBacktestConfig(
        top_k=1, rebalance_every=5, buy_cost=0, sell_cost=0, slippage=0
    )
    blocked = backtest_ranking(
        market.with_columns(pl.lit(False).alias("can_buy")), signal, config
    )
    assert blocked.trades.is_empty()
    assert blocked.daily["nav"].n_unique() == 1
    broken = market.with_columns(
        pl.when(pl.col("datetime") == datetime(2025, 1, 3))
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    with pytest.raises(ValueError, match="missing or invalid held price"):
        backtest_ranking(broken, signal, config)


def test_rank_ic_and_groups_do_not_manufacture_signal_from_ties():
    """
    @brief 验证排名并列时不产生虚假的 Rank IC 或分组信号。
    """
    predictions = pl.DataFrame(
        {
            "datetime": [datetime(2025, 1, 1)] * 5,
            "vt_symbol": ["A", "B", "C", "D", "E"],
            "label": [0.1, 0.2, 0.3, 0.4, 0.5],
            "prediction": [1.0] * 5,
        }
    )
    constant = evaluate_predictions(predictions)
    assert constant.daily_ic.is_empty()
    assert constant.group_returns.is_empty()
    ranked = evaluate_predictions(
        predictions.with_columns(pl.col("label").alias("prediction"))
    )
    assert ranked.metrics["mean_rank_ic"] == pytest.approx(1)
    assert ranked.group_returns["mean_return"].to_list() == [0.1, 0.2, 0.3, 0.4, 0.5]


def test_experiment_writes_reviewable_results_and_failure_manifest(tmp_path):
    """
    @brief 验证训练实验保存可检查的产物和失败记录。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    factors, market = model_frames()
    factors.write_parquet(tmp_path / "factors.parquet")
    market.write_parquet(tmp_path / "market.parquet")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "model": {"parameters": {"epochs": 1}},
        "market": {"file": "market.parquet"}, "factors": {"file": "factors.parquet"},
    }), encoding="utf-8")
    output = run_experiment(config, output_root=tmp_path / "ok")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    for name in (
        "model.pkl",
        "split.json",
    ):
        assert (output / name).is_file()
    assert not (output / "metrics.json").exists()
    assert not (output / "portfolio_daily.csv").exists()
    with pytest.raises(ValueError, match="unknown model"):
        run_experiment(
            config, model_name="bad", output_root=tmp_path / "failed"
        )
    failed = next((tmp_path / "failed").glob("*/manifest.json"))
    assert json.loads(failed.read_text(encoding="utf-8"))["status"] == "failed"


def test_experiment_reuses_existing_pool_formulas_without_modifying_pool(tmp_path, monkeypatch):
    """
    @brief 验证实验复用冻结池公式且保留源池文件。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    factors, market = model_frames()
    market_path = tmp_path / "market.parquet"
    market.write_parquet(market_path)
    payload = {
        "schema_version": 1,
        "mode": "ga_candidate_pool_selection",
        "inference_ready": True,
        "sample": {
            "normalization": "daily cross-section centered unit L2 norm on fixed training sample",
            "warmup_bars": 2,
            "train_end_exclusive": "2025-02-01T00:00:00",
        },
        "alphas": [
            {"name": "effective_price", "formula": "close", "weight": -0.5},
            {
                "name": "effective_change",
                "formula": "close / Ref(close, 1) - 1",
                "weight": 0.3,
            },
        ],
    }
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(payload), encoding="utf-8")
    before = pool_path.read_bytes()
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "model": {"parameters": {"epochs": 1}},
                "market": {"file": "market.parquet"},
                "factors": {"pool": "pool.json"},
                "label": {"horizon": 2},
                "backtest": {"top_k": 3},
                "output_root": "output",
            }
        ),
        encoding="utf-8",
    )
    output = run_experiment(config)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["feature_names"] == ["effective_price", "effective_change"]
    assert manifest["factor_selection_boundary_verified"]
    artifact = ModelArtifact.load(output / "model.pkl")
    assert artifact.metadata["factor_train_end_exclusive"] == payload["sample"]["train_end_exclusive"]
    assert artifact.metadata["source"]["status"] == "complete"
    assert (
        (output / "pool.snapshot.json").read_bytes() == before == pool_path.read_bytes()
    )

    # The unified config supplies the market settings to modeling as well as replay.
    source = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    unified = json.loads(source.read_text(encoding="utf-8"))
    unified["parquet"].update(
        root="shared-market", symbols="SHSE.600000", skip_zero_volume=True
    )
    unified["modeling"]["model"]["parameters"]["epochs"] = 1
    unified["modeling"]["factors"]["pool"] = str(pool_path)
    unified_config = tmp_path / "config_runtime.json"
    unified_config.write_text(json.dumps(unified), encoding="utf-8")
    captured = {}
    feed = "vnpy.datafeed.datafeed_data_market_store.ParquetDataFeed"
    monkeypatch.setattr(f"{feed}.__init__", lambda self, root: captured.update(root=root))
    monkeypatch.setattr(
        f"{feed}.load_frame", lambda self, **kwargs: captured.update(kwargs) or market
    )
    output = run_experiment(unified_config, output_root=tmp_path / "unified")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert captured["root"] == str(Path("shared-market").resolve())
    assert captured["symbols"] == ("SHSE.600000",)
    assert captured["skip_zero_volume"] is True


def test_insufficient_history_fails_instead_of_silently_overlapping_splits():
    """
    @brief 验证样本不足时报告错误而不重叠日期分段。
    """
    factors, market = model_frames()
    end = market["datetime"].min() + timedelta(days=7)
    with pytest.raises(ValueError, match="empty after"):
        workflow().run_frames(
            factors.filter(pl.col("datetime") <= end),
            market.filter(pl.col("datetime") <= end),
        )
