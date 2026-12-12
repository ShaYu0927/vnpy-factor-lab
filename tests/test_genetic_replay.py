"""Exercise GP search dispatch, candidate selection and configuration."""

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
from vnpy.alpha.mining.ga.ga_population import Fitness, Individual
from vnpy.alpha.mining.mining_diversity import TrainingDiversity
from vnpy.alpha.mining.mining_replay import (
    parse_genetic_replay_config, select_replay_alphas,
)
from vnpy.alpha.mining.mining_schema import Candidate
from vnpy.config.config_runtime_config import load_runtime_config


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


@pytest.mark.parametrize("strategy", ["random_gp", "warm_start"])
def test_application_runs_gp_search_only(tmp_path, monkeypatch, application, strategy):
    config_path, _ = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw["genetic_search"]["evolution"]["strategy"] = strategy
    config_path.write_text(json.dumps(raw), encoding="utf-8")

    def unexpected_replay(*args, **kwargs):
        pytest.fail("GP search should not start replay")

    monkeypatch.setattr(application.replay, "run", unexpected_replay)
    response = application.run(load_runtime_config(config_path))
    assert set(response) == {"genetic_search"}
    result = response["genetic_search"]
    assert result.candidates
    assert result.split.train_count == 28
    assert result.holdout == ()
    assert not (tmp_path / "evolution").exists()
    assert not (tmp_path / "evaluation").exists()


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


def test_gp_archive_persists_values_and_reuses_market_cache(tmp_path, application):
    import duckdb

    config_path, _ = write_runtime(tmp_path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    raw["genetic_search"]["database_path"] = "research.duckdb"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    config = load_runtime_config(config_path)
    first = application.run(config)["genetic_search"]
    second = application.run(config)["genetic_search"]

    with duckdb.connect(str(tmp_path / "research.duckdb"), read_only=True) as connection:
        runs = connection.execute(
            "SELECT run_id, snapshot_id, status FROM evolution_runs"
        ).fetchall()
        assert {row[0] for row in runs} == {first.archive_run_id, second.archive_run_id}
        assert len({row[1] for row in runs}) == 1
        assert runs[0][1] is not None
        assert {row[2] for row in runs} == {"complete"}
        assert connection.execute("SELECT count(*) FROM evolution_bars").fetchone()[0] == 480
        assert connection.execute("SELECT count(*) FROM evolution_snapshot_bars").fetchone()[0] == 240
        assert connection.execute("SELECT count(*) FROM evolution_generations").fetchone()[0] > 0
        values = connection.execute("""
            SELECT count(*) FROM evolution_factor_values JOIN evolution_scores
            USING (run_id, evaluation_id)
            WHERE segment = 'train' AND factor_value IS NOT NULL
        """).fetchone()[0]
        assert values > 0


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
