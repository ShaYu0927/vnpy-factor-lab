"""Shared boundaries and sample accounting must agree across both entry points."""

from datetime import datetime, timedelta
import json
from pathlib import Path

import polars as pl
import pytest

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.expression.expression_node import FieldNode, OperatorNode, WindowNode
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_fitness import FitnessEvaluator
from vnpy.alpha.mining.mining_evolution import search
from vnpy.alpha.modeling.modeling_evaluation_config import (
    FactorEvaluationConfig,
    parse_evaluation_config,
)
from vnpy.alpha.modeling.modeling_runtime_evaluation import (
    evaluate_frames,
    run_factor_evaluation,
)
from vnpy.alpha.alpha_time_split import (
    TimeSplitConfig,
    build_session_split,
    parse_time_split_config,
)
from vnpy.config.config_runtime_config import load_runtime_config


def market_frame() -> pl.DataFrame:
    """
    @brief 构造包含可切分交易日期的行情表。
    """
    return pl.DataFrame(
        [
            {
                "datetime": datetime(2026, 1, 1) + timedelta(days=day),
                "vt_symbol": f"S{asset}",
                "close": 100 * (1 + (asset + 1) * 0.001) ** day,
                "volume": 1000 + asset,
            }
            for day in range(56)
            for asset in range(12)
        ]
    )


def test_split_is_based_on_dates_despite_shuffling_and_missing_stocks():
    """
    @brief 验证乱序及缺少部分股票时仍按交易日期切分。
    """
    market = market_frame()
    expected = build_session_split(market["datetime"].to_list(), TimeSplitConfig())
    uneven = market.filter(
        ~((pl.col("vt_symbol") == "S0") & (pl.col("datetime").dt.day() % 2 == 0))
    )
    actual = build_session_split(
        uneven.sample(fraction=1, shuffle=True, seed=5)["datetime"].to_list(),
        TimeSplitConfig(),
    )
    assert actual == expected
    assert actual.train_count == 39
    assert len(actual.dates_for("holdout")) == 17
    assert actual.as_dict()["train"]["end"] < actual.as_dict()["holdout"]["start"]


@pytest.mark.parametrize("fraction", [True, 0, 1, -0.1, float("nan"), "0.7"])
def test_invalid_fraction_is_rejected(fraction):
    """
    @brief 验证无效训练比例会被拒绝。

    @param fraction (object)
    """
    with pytest.raises(ValueError):
        TimeSplitConfig(fraction)


def test_too_short_calendar_does_not_silently_clamp_boundary():
    """
    @brief 验证交易日太少时会显式报错。
    """
    with pytest.raises(ValueError, match="at least one"):
        build_session_split([datetime(2026, 1, 1)], TimeSplitConfig())
    with pytest.raises(ValueError, match="at least one"):
        build_session_split(
            [datetime(2026, 1, 1), datetime(2026, 1, 2)], TimeSplitConfig(0.1)
        )


def test_legacy_config_is_supported_and_conflicting_settings_fail():
    """
    @brief 验证兼容旧配置并拒绝冲突设置。
    """
    assert (
        parse_time_split_config(
            {"factor_evaluation": {"train_fraction": 0.8}}
        ).train_fraction
        == 0.8
    )
    with pytest.raises(ValueError, match="conflicting"):
        parse_time_split_config(
            {
                "time_split": {"train_fraction": 0.8},
                "factor_evaluation": {"train_fraction": 0.7},
            }
        )


def test_runtime_report_and_genetic_scorer_use_shared_eighty_percent(tmp_path):
    """
    @brief 验证评价报告与遗传评分器共用 80% 的训练边界。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    source = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["time_split"]["train_fraction"] = 0.8
    raw["genetic_search"]["evolution"]["strategy"] = "random_gp"
    raw["expression_iteration"]["search_space"]["max_depth"] = 4
    config_path = tmp_path / "config_runtime.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    runtime = load_runtime_config(config_path)
    report = parse_evaluation_config(
        runtime.raw["factor_evaluation"], tmp_path, time_split=runtime.time_split
    )
    options = EvolutionConfig(
        min_assets=3, min_days=2, train_fraction=runtime.time_split.train_fraction
    )
    market = market_frame()
    report_split = build_session_split(
        market["datetime"].to_list(), TimeSplitConfig(report.train_fraction)
    )
    scorer = FitnessEvaluator(market, options, split=report_split)
    assert scorer.split.train_count == 44
    assert len(scorer.split.dates_for("holdout")) == 12
    assert scorer.split_date == report_split.holdout_start


def test_evolution_entrypoint_reads_shared_fraction(tmp_path, monkeypatch):
    """
    @brief 验证遗传搜索入口读取共享的训练比例。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    source = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["time_split"]["train_fraction"] = 0.8
    raw["genetic_search"]["evolution"].update(
        strategy="random_gp", population_size=20, generations=1,
    )
    raw["expression_iteration"]["search_space"]["max_depth"] = 4
    raw["expression_iteration"]["output_root"] = str(tmp_path / "mining")
    config_path = tmp_path / "config_runtime.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    market = market_frame().with_columns(
        pl.col("close").alias("open"),
        pl.col("close").alias("high"),
        pl.col("close").alias("low"),
    )
    monkeypatch.setattr(
        "vnpy.alpha.mining.mining_evolution.ParquetDataFeed.__init__",
        lambda self, root: None,
    )
    monkeypatch.setattr(
        "vnpy.alpha.mining.mining_evolution.ParquetDataFeed.load_frame",
        lambda self, **kwargs: market,
    )
    runtime = load_runtime_config(config_path)
    result = search(runtime, runtime.options.evolution)
    assert result.split.train_count == 44
    assert len(result.split.dates_for("holdout")) == 12
    assert len(result.candidates) == 20
    assert not (tmp_path / "mining").exists()
    admissions = result.seed_admission
    assert len(admissions) == len(runtime.options.alphas)
    assert sum(row["status"] == "admitted" for row in admissions) >= 1
    assert any(
        item.origin == "seed"
        and item.seed_name in {alpha["name"] for alpha in raw["alphas"]}
        for item in result.candidates
    )
    assert len(result.holdout) == 20


def test_imported_report_reuses_runtime_boundary_even_with_old_options(
    tmp_path, monkeypatch
):
    """
    @brief 验证导入后的评价报告沿用主程序的日期边界。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    source = Path(__file__).resolve().parents[1] / "config/config_runtime.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw["time_split"]["train_fraction"] = 0.8
    raw["genetic_search"]["evolution"]["strategy"] = "random_gp"
    raw["expression_iteration"]["search_space"]["max_depth"] = 4
    config_path = tmp_path / "config_runtime.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    runtime = load_runtime_config(config_path)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    market_frame().write_parquet(snapshot / "2026-01-01.parquet")

    def capture(market, factors, definitions, options, **kwargs):
        """
        @brief 捕获传入因子评价函数的日期划分信息。

        @param market (pl.DataFrame)
        @param factors (pl.DataFrame)
        @param definitions (Sequence[dict])
        @param options (FactorEvaluationConfig)
        @param kwargs (Any) 可变关键字参数。
        """
        return options, kwargs["split"]

    monkeypatch.setattr(
        "vnpy.alpha.modeling.modeling_runtime_evaluation.evaluate_frames", capture
    )
    options, split = run_factor_evaluation(
        runtime,
        FactorEvaluationConfig(),
        AlphaEngine([Alpha("price", "close")]),
        [{"name": "price", "formula": "close"}],
        snapshot={"root": str(snapshot)},
    )
    assert options.train_fraction == 0.8
    assert split.train_count == 44


def test_report_and_fitness_sample_losses_match_and_holdout_has_six_days(tmp_path):
    """
    @brief 验证因子评价和适应度计算统计相同的样本损失。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    market = market_frame()
    alphas = [Alpha("mean5", "Mean(close, 5)"), Alpha("constant", "close - close")]
    factors = AlphaEngine(alphas).calculate(market)
    options = FactorEvaluationConfig(
        periods=(1, 10), quantiles=3, min_assets=3, output_root=str(tmp_path)
    )
    result = evaluate_frames(
        market,
        factors,
        [{"name": a.name, "formula": a.formula} for a in alphas],
        options,
    )
    output = Path(result["output"])
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert manifest["time_split"]["train"]["sessions"] == 39
    assert manifest["time_split"]["holdout"]["sessions"] == 17
    assert (
        json.loads((output / "split.json").read_text(encoding="utf-8"))
        == manifest["time_split"]
    )
    assert (
        next(
            r
            for r in manifest["label_capacity"]
            if r["segment"] == "holdout" and r["period"] == 10
        )["max_label_days"]
        == 6
    )
    tree = OperatorNode("ts_mean", (FieldNode("close"), WindowNode(5)))
    for period in (1, 10):
        evolution = EvolutionConfig(period=period, min_assets=3, min_days=2)
        scorer = FitnessEvaluator(market, evolution)
        for holdout, segment in ((False, "train"), (True, "holdout")):
            row = next(
                r
                for r in rows
                if r["factor"] == "mean5"
                and r["period"] == period
                and r["segment"] == segment
            )
            fitness = scorer.score(tree, holdout=holdout)
            assert fitness.ic_days == row["ic_days"]
            for key, value in fitness.sample_counts.items():
                assert row[key] == value
            assert (
                row["ic_rows"]
                + sum(row[key + "_rows"] for key in manifest["sample_loss_order"])
                == row["input_rows"]
            )
            assert (
                row["ic_days"]
                + sum(row[key + "_days"] for key in manifest["sample_loss_order"])
                == row["input_days"]
            )
    holdout10 = next(
        r
        for r in rows
        if r["factor"] == "mean5" and r["period"] == 10 and r["segment"] == "holdout"
    )
    assert holdout10["ic_days"] == 6
    assert holdout10["missing_future_days"] == 11
    assert all(
        r["status"] == "skipped" and r["constant_factor_days"] > 0
        for r in rows
        if r["factor"] == "constant"
    )


def test_missing_prices_are_counted_and_holdout_changes_cannot_affect_training():
    """
    @brief 验证缺失价格被计数，且修改留出段行情不会影响训练样本。
    """
    market = market_frame()
    options = EvolutionConfig(min_assets=3, min_days=2)
    changed = market.with_columns(
        pl.when(
            (pl.col("datetime") == datetime(2026, 1, 4)) & (pl.col("vt_symbol") == "S0")
        )
        .then(None)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    baseline = FitnessEvaluator(changed, options)
    first = baseline.score(FieldNode("volume"))
    assert first.sample_counts["invalid_price_rows"] == 2
    assert first.sample_counts["invalid_price_days"] == 0
    changed_holdout = changed.with_columns(
        pl.when(pl.col("datetime") >= baseline.split_date)
        .then(pl.lit(None))
        .otherwise(pl.col("close"))
        .alias("close")
    )
    assert (
        FitnessEvaluator(changed_holdout, options).score(FieldNode("volume")) == first
    )
