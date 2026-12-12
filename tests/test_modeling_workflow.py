"""Verify common model contracts, temporal isolation, ranking and fee accounting."""

from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys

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
    FrameDataset,
)
from vnpy.alpha.modeling.modeling_evaluation import evaluate_predictions
from vnpy.alpha.modeling.modeling_experiment import demo_frames, run_experiment
from vnpy.alpha.modeling.modeling_workflow import AlphaModelWorkflow, TrainingConfig


def workflow(model=None, **kwargs):
    return AlphaModelWorkflow(
        ["factor_1", "factor_2"], horizon=2, model=model, standardize=True, **kwargs
    )


def test_shared_calendar_does_not_jump_missing_stock_endpoints():
    factors, market = demo_frames()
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
    factors, market = demo_frames()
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
    assert result.artifact.preprocessor.means["factor_1"] == pytest.approx(
        split.train["factor_1"].mean()
    )
    changed = factors.with_columns(
        pl.when(pl.col("datetime") >= valid_start)
        .then(pl.col("factor_1") + 1e6)
        .otherwise(pl.col("factor_1"))
        .alias("factor_1")
    )
    rerun = workflow().run_frames(changed, market)
    assert result.artifact.preprocessor.means == rerun.artifact.preprocessor.means
    np.testing.assert_allclose(
        result.artifact.model.model.coef_, rerun.artifact.model.model.coef_
    )
    assert not hasattr(result, "prediction_frames")


@pytest.mark.parametrize(
    "name", ["linear", "lasso", "ridge", "random_forest", "lightgbm", "mlp"]
)
def test_algorithms_share_workflow_and_saved_inference(tmp_path, name):
    if name == "mlp":
        # Native DLL import failures can crash pytest; probe optional Torch in isolation.
        probe = subprocess.run(
            [sys.executable, "-c", "import torch"], capture_output=True, timeout=30
        )
        if probe.returncode:
            pytest.skip(
                "installed PyTorch cannot import in this environment (native DLL loading)"
            )
    options = {
        "random_forest": {"n_estimators": 3, "max_depth": 3},
        "lightgbm": {
            "num_boost_round": 3,
            "early_stopping_rounds": 2,
            "log_evaluation_period": 0,
        },
        "mlp": {
            "input_size": 2,
            "hidden_sizes": (4,),
            "n_epochs": 2,
            "eval_steps": 1,
            "seed": 42,
        },
    }
    factors, market = demo_frames()
    model = create_model(name, **options.get(name, {}))
    result = workflow(model).run_frames(factors, market)
    assert result.split.train.columns == [
        "datetime",
        "vt_symbol",
        "factor_1",
        "factor_2",
        "label",
    ]
    assert result.artifact.feature_names == ("factor_1", "factor_2")
    path = tmp_path / f"{name}.pkl"
    result.artifact.save(path)
    restored = ModelArtifact.load(path)
    latest = factors.filter(pl.col("datetime") == factors["datetime"].max())
    assert restored.predict_frame(latest).equals(result.artifact.predict_frame(latest))


@pytest.mark.parametrize("name", ["linear", "lasso"])
def test_linear_models_do_not_fit_validation_labels(name):
    train = pl.DataFrame(
        {
            "datetime": [datetime(2025, 1, 1), datetime(2025, 1, 2)],
            "vt_symbol": ["A", "A"],
            "factor": [1.0, 2.0],
            "label": [1.0, 2.0],
        }
    )
    valid = train.with_columns(
        pl.col("datetime") + timedelta(days=4), pl.lit(1e6).alias("label")
    )
    models = [create_model(name) for _ in range(2)]
    models[0].fit(FrameDataset(train, valid, train))
    models[1].fit(
        FrameDataset(train, valid.with_columns(pl.lit(-1e6).alias("label")), train)
    )
    np.testing.assert_allclose(models[0].model.coef_, models[1].model.coef_)


class CustomModel(AlphaModel):
    """Deliberately has no .model object: workflow must honor the public interface."""

    def fit(self, dataset):
        assert dataset.fetch_learn(Segment.TEST).is_empty()
        self.features = dataset.fetch_learn(Segment.TRAIN).columns[2:-1]

    def predict(self, dataset, segment):
        return dataset.fetch_infer(segment)[self.features[0]].to_numpy()


def test_custom_model_uses_public_predict_for_latest_and_history():
    factors, market = demo_frames()
    result = workflow(CustomModel()).run_frames(factors, market)
    latest = factors.filter(pl.col("datetime") == factors["datetime"].max())
    assert result.artifact.predict_frame(latest).height == 12


def test_repeated_training_keeps_previous_artifact_independent():
    factors, market = demo_frames()
    common = workflow()
    first = common.train_frames(factors, market)
    before = first.artifact.predict_frame(factors)
    changed = factors.with_columns((pl.col("factor_1") * 3 + 7).alias("factor_1"))
    second = common.train_frames(changed, market)
    assert first.artifact.model is not second.artifact.model
    assert first.artifact.preprocessor is not second.artifact.preprocessor
    assert first.artifact.predict_frame(factors).equals(before)
    assert first.artifact.preprocessor.means != second.artifact.preprocessor.means


def test_training_only_and_grouped_configuration():
    factors, market = demo_frames()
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
    factors, market = demo_frames()
    with pytest.raises(ValueError, match="factor selection used data"):
        workflow().run_frames(factors, market, factor_train_end="2026-01-01")
    # Do not round an intraday training boundary down to its date.
    with pytest.raises(ValueError, match="factor selection used data"):
        workflow().run_frames(factors, market, factor_train_end="2025-03-14T12:00:00")


def tiny_market():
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
    config = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    output = run_experiment(config, demo=True, output_root=tmp_path / "ok")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete" and manifest["synthetic_demo"]
    for name in (
        "model.pkl",
        "split.json",
    ):
        assert (output / name).is_file()
    assert not (output / "metrics.json").exists()
    assert not (output / "portfolio_daily.csv").exists()
    with pytest.raises(ValueError, match="unknown model"):
        run_experiment(
            config, demo=True, model_name="bad", output_root=tmp_path / "failed"
        )
    failed = next((tmp_path / "failed").glob("*/manifest.json"))
    assert json.loads(failed.read_text(encoding="utf-8"))["status"] == "failed"


def test_experiment_reuses_existing_pool_formulas_without_modifying_pool(tmp_path, monkeypatch):
    factors, market = demo_frames()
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
    assert (
        (output / "pool.snapshot.json").read_bytes() == before == pool_path.read_bytes()
    )

    # The unified config supplies the market settings to modeling as well as replay.
    source = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    unified = json.loads(source.read_text(encoding="utf-8"))
    unified["parquet"].update(
        root="shared-market", symbols="SHSE.600000", skip_zero_volume=True
    )
    unified["modeling"]["factors"]["pool"] = str(pool_path)
    unified_config = tmp_path / "config_runtime.json"
    unified_config.write_text(json.dumps(unified), encoding="utf-8")
    captured = {}
    feed = "vnpy.alpha.modeling.modeling_experiment.ParquetDataFeed"
    monkeypatch.setattr(f"{feed}.__init__", lambda self, root: captured.update(root=root))
    monkeypatch.setattr(
        f"{feed}.load_frame", lambda self, **kwargs: captured.update(kwargs) or market
    )
    output = run_experiment(unified_config, output_root=tmp_path / "unified")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert captured["root"] == "shared-market"
    assert captured["symbols"] == "SHSE.600000"
    assert captured["skip_zero_volume"] is True


def test_insufficient_history_fails_instead_of_silently_overlapping_splits():
    factors, market = demo_frames()
    end = market["datetime"].min() + timedelta(days=7)
    with pytest.raises(ValueError, match="empty after"):
        workflow().run_frames(
            factors.filter(pl.col("datetime") <= end),
            market.filter(pl.col("datetime") <= end),
        )
