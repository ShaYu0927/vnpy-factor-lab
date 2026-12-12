"""Exercise the bridge from genetic offspring to actual holdout FACTOR events."""

from datetime import datetime, timedelta
import json
from pathlib import Path

import polars as pl
import pytest

from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_time_split import TimeSplitConfig
from vnpy.alpha.expression.expression_node import FieldNode
from vnpy.alpha.mining.ga.ga_fitness import FitnessEvaluator
from vnpy.alpha.mining.ga.ga_population import Fitness, Individual
from vnpy.alpha.mining.mining_diversity import TrainingDiversity
from vnpy.alpha.mining.mining_replay import (
    parse_genetic_replay_config, select_replay_alphas,
)
from vnpy.alpha.mining.mining_schema import Candidate
from vnpy.config.config_runtime_config import load_runtime_config
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.factor.factor_realtime_module import RealtimeFactorModule


@pytest.fixture
def application():
    with ApplicationRuntime() as instance:
        yield instance


def write_runtime(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "market" / "SHSE_2026" / "dists_day_bar.parquet"
    source.parent.mkdir(parents=True)
    first = datetime(2026, 1, 1)
    rows = []
    for day in range(40):
        for asset in range(6):
            close = (10 + asset) * (1 + 0.002 * (asset + 1)) ** day
            rows.append({
                "trade_date": (first + timedelta(days=day)).date().isoformat(),
                "symbol": f"SHSE.{600000 + asset}",
                "open": close * 0.99, "high": close * 1.02,
                "low": close * 0.98, "close": close,
                "volume": 1000.0 + asset * 20, "amount": close * (1000 + asset * 20),
            })
    pl.DataFrame(rows).write_parquet(source)
    raw = {
        "mode": "parquet", "time_split": {"train_fraction": 0.7},
        "parquet": {
            "root": str(source.parents[1]), "start": "2026-01-01", "end": "2026-02-09",
            "markets": "SHSE", "batch_size": 2, "progress_every": 10000,
        },
        "alphas": [{"name": "mean3", "formula": "Mean(close, 3)"}],
        "expression_iteration": {
            "enabled": False,
            "search_space": {
                "fields": ["open", "close", "volume"], "windows": [1, 3],
                "max_depth": 4, "max_nodes": 20, "max_lookback": 10,
            },
        },
        "genetic_search": {
            "enabled": True, "select_top": 2, "output_root": "evolution",
            "evolution": {
                "population_size": 8, "generations": 3, "elite_size": 2,
                "tournament_size": 3, "min_assets": 3, "min_days": 4,
            },
        },
        "factor_evaluation": {
            "enabled": True, "periods": [1], "min_assets": 3,
            "quantiles": 3, "output_root": "evaluation",
        },
    }
    config = tmp_path / "config_runtime.json"
    config.write_text(json.dumps(raw), encoding="utf-8")
    return config, source


def individual(field, score, direction=1, outcome="scored"):
    tree = FieldNode(field)
    return Individual(
        Candidate(tree, 2, 1, (field,)),
        Fitness(score, score * direction, 10, 1, direction=direction, outcome=outcome),
        "mutation",
    )


def test_selection_keeps_training_direction_and_ignores_invalid_or_duplicate_candidates():
    fixed = (Alpha("price", "close"),)
    definitions, records = select_replay_alphas((
        individual("close", 1), individual("high", 0.99, outcome="insufficient_samples"),
        individual("volume", 0.9, -1), individual("volume", 0.8),
        individual("open", 0.7), individual("low", 0),
    ), fixed, 2)
    assert definitions[0] == fixed[0]
    assert [row["source_formula"] for row in records] == ["volume", "open"]
    assert records[0]["training"]["direction"] == -1
    values = AlphaEngine(definitions).calculate(pl.DataFrame({
        "datetime": [datetime(2026, 1, 1)], "vt_symbol": ["S0"],
        "close": [10.0], "volume": [100.0], "open": [9.0],
    }))
    assert values[definitions[1].name][0] == -100
    assert values[definitions[2].name][0] == 9
    with pytest.raises(ValueError, match="no new candidates"):
        select_replay_alphas((individual("close", 1), individual("volume", 0)), fixed, 2)


def test_diversity_filters_correlated_rankings_and_records_rejections():
    rows = []
    for day in range(4):
        for i, volume in enumerate([1, 4, 2, 3]):
            rows.append({"datetime": datetime(2026, 1, 1) + timedelta(days=day),
                         "vt_symbol": str(i), "close": float(i + 1),
                         "high": float(10 - i), "volume": float(volume)})
    diversity = TrainingDiversity(pl.DataFrame(rows), min_assets=3, min_days=3)
    audit = []
    _, selected = select_replay_alphas(
        (individual("close", 1), individual("high", .9), individual("volume", .8)),
        (), 2, diversity=diversity, threshold=.9, audit=audit,
    )
    assert [row["source_formula"] for row in selected] == ["close", "volume"]
    assert audit[0]["reason"] == "correlated"
    assert audit[0]["absolute_correlation"] == pytest.approx(1)


def test_diverse_selection_uses_training_only(tmp_path, application):
    config_path, source = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw["genetic_search"]["diversity"] = {"enabled": True, "max_correlation": .9}
    raw["factor_evaluation"]["enabled"] = False
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    runtime = load_runtime_config(config_path)
    first = application.run(runtime)
    manifest = json.loads((Path(first["genetic_search"]["output"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["diversity"]["enabled"]
    assert manifest["diversity"]["rejected"]
    original = pl.read_parquet(source)
    original.with_columns([
        pl.when(pl.col("trade_date") >= "2026-01-29")
        .then(pl.col(name) * (pl.col("symbol").str.slice(-1).cast(pl.Int64) + 2))
        .otherwise(pl.col(name)).alias(name)
        for name in ("open", "high", "low", "close", "amount")
    ]).write_parquet(source)
    second = application.run(runtime)
    assert second["genetic_search"]["selected"] == first["genetic_search"]["selected"]


@pytest.mark.parametrize("strategy", ["random_gp", "warm_start"])
def test_real_search_replays_frozen_factors_only_on_holdout_and_ignores_holdout_for_selection(
    tmp_path, monkeypatch, application, strategy,
):
    config_path, source = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if strategy == "warm_start":
        raw["genetic_search"]["evolution"].update(
            strategy=strategy, population_size=5, elite_size=1, attempts_per_generation=100,
        )
        config_path.write_text(json.dumps(raw), encoding="utf-8")
    runtime = load_runtime_config(config_path)
    engine = application.module_engine
    published = []
    original_publish = RealtimeFactorModule._publish_sample
    original_score = FitnessEvaluator.score

    def capture(self, event, sample, result):
        published.append(sample)
        original_publish(self, event, sample, result)

    def training_only(self, tree, *, holdout=False):
        assert not holdout, "holdout scores must not feed genetic selection"
        return original_score(self, tree)

    monkeypatch.setattr(RealtimeFactorModule, "_publish_sample", capture)
    monkeypatch.setattr(FitnessEvaluator, "score", training_only)
    first = application.run(runtime)
    selected = first["genetic_search"]["selected"]
    output = Path(first["genetic_search"]["output"])
    frozen = json.loads((output / "alphas.selected.json").read_text(encoding="utf-8"))
    assert len(selected) == 2
    assert frozen["selected"] == selected
    assert frozen["alphas"][0] == runtime.raw["alphas"][0]
    assert len(frozen["alphas"]) == 3
    assert not list(output.glob("generation_*.json"))
    cutoff = datetime.fromisoformat(first["replay"]["publish_from"])
    assert cutoff.day == 29
    assert first["replay"]["warmup_bars"] == 28 * 6
    assert first["replay"]["replay_bars"] == 12 * 6
    assert first["replay"]["factor_samples"] == 12 * 6
    assert first["replay"]["strategy_samples"] == 12 * 6
    assert len(published) == 12 * 6
    assert min(sample.datetime for sample in published) == cutoff
    first_mean = published[0].features["mean3"]

    market = ParquetDataFeed(runtime.parquet.root).load_frame(
        start=runtime.parquet.start, end=runtime.parquet.end, markets="SHSE",
    )
    calculated = AlphaEngine([Alpha(**row) for row in frozen["alphas"]]).calculate(market)
    expected = {
        (row["datetime"], row["vt_symbol"]): row for row in calculated.iter_rows(named=True)
    }
    for sample in published:
        row = expected[(sample.datetime, sample.symbol)]
        for alpha in frozen["alphas"]:
            assert sample.features[alpha["name"]] == pytest.approx(row[alpha["name"]])
    assert engine.get_context("factor").get_state("warmup_samples") > 0
    assert not engine.is_module_started("factor")
    assert not engine.is_module_started("strategy")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    if strategy == "warm_start":
        assert len(manifest["seed_runs"]) == 1
        assert manifest["seed_runs"][0]["seed_name"] == "mean3"
        assert manifest["seed_runs"][0]["best"]["score"] >= manifest["seed_admission"][0]["training_score"]
    report = Path(first["evaluation"]["output"])
    report_manifest = json.loads((report / "manifest.json").read_text(encoding="utf-8"))
    assert report_manifest["alphas"] == frozen["alphas"]
    assert report_manifest["time_split"] == frozen["time_split"]

    # Alter every holdout price while leaving all training rows untouched.
    original = pl.read_parquet(source)
    changed = original.with_columns([
        pl.when(pl.col("trade_date") >= cutoff.date().isoformat())
        .then(pl.col(name) * (pl.col("symbol").str.slice(-1).cast(pl.Int64) + 2))
        .otherwise(pl.col(name)).alias(name)
        for name in ("open", "high", "low", "close", "amount")
    ])
    changed.write_parquet(source)
    published.clear()
    second = application.run(runtime)
    assert second["genetic_search"]["selected"] == selected
    assert second["genetic_search"]["output"] != str(output)
    assert second["replay"]["strategy_samples"] == 12 * 6
    assert len(published) == 12 * 6
    assert all(sample.datetime >= cutoff for sample in published)
    assert published[0].features["mean3"] != pytest.approx(first_mean)


def test_disabled_genetic_search_preserves_regular_replay(tmp_path, application):
    config_path, _ = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw["genetic_search"]["enabled"] = False
    raw["factor_evaluation"]["enabled"] = False
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    result = application.run(load_runtime_config(config_path))
    assert "genetic_search" not in result
    assert "publish_from" not in result
    assert result["strategy_samples"] == 38 * 6
    assert not (tmp_path / "evolution").exists()


def test_replay_failure_is_recorded_without_a_complete_manifest(tmp_path, monkeypatch, application):
    config_path, _ = write_runtime(tmp_path)

    def fail(*args, **kwargs):
        raise RuntimeError("replay failed for test")

    monkeypatch.setattr(application.replay, "run", fail)
    with pytest.raises(RuntimeError, match="replay failed for test"):
        application.run(load_runtime_config(config_path))
    path = next((tmp_path / "evolution").glob("*/manifest.json"))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    assert "replay failed for test" in manifest["error"]
    assert (path.parent / "alphas.selected.json").is_file()


@pytest.mark.parametrize("raw", [
    {"enabled": "yes"}, {"enabled": True, "select_top": 0},
    {"enabled": True, "unexpected": 1},
    {"enabled": True, "evolution": {"train_fraction": 0.8}},
    {"enabled": True, "evolution": {"population_size": 2}},
])
def test_invalid_genetic_replay_options_fail_before_reading_data(tmp_path, raw):
    with pytest.raises(ValueError):
        parse_genetic_replay_config(raw, tmp_path, TimeSplitConfig())


@pytest.mark.parametrize("branch", ["history_batch", "parquet_import"])
def test_genetic_replay_rejects_other_execution_modes(tmp_path, branch):
    config_path, _ = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw[branch] = {"enabled": True}
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="requires replay"):
        load_runtime_config(config_path)
