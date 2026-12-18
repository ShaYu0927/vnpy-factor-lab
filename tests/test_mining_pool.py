"""Exercise cancellation, fixed samples and GA integration of the alpha pool."""

from datetime import datetime, timedelta
import json

import numpy as np
import polars as pl
import pytest

from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.mining.mining_calculator import VnpyAlphaCalculator
from vnpy.alpha.mining.mining_pool import PoolConfig, SynergisticAlphaPool
from vnpy.alpha.mining.mining_synergy import run_synergy


def sample_frames():
    """
    @brief Noise is orthogonal to the return and dominates the first factor.
    """
    signal = np.array([-3., -1., 1., 3.])
    noise = np.array([1., -1., -1., 1.]) * 10
    first = datetime(2026, 1, 1)
    market, labels = [], []
    for day in range(10):
        for asset in range(4):
            at = first + timedelta(days=day)
            market.append({
                "datetime": at, "vt_symbol": f"S{asset}",
                "open": float(100 + signal[asset] + noise[asset]),
                "high": float(200 + signal[asset]), "low": float(50 + noise[asset]),
                "close": float(100 * (1 + signal[asset] / 100) ** day),
                "volume": float(1000 + noise[asset]),
            })
            labels.append({"datetime": at, "vt_symbol": f"S{asset}",
                           "exit_date": at + timedelta(days=2), "label": float(signal[asset] / 100)})
    return pl.DataFrame(market), pl.DataFrame(labels)


def calculator(market=None, labels=None, **kwargs):
    """
    @brief 构造在固定训练样本上评价因子的计算器。

    @param market (pl.DataFrame)
    @param labels (pl.DataFrame)
    @param kwargs (Any) 可变关键字参数。
    """
    original_market, original_labels = sample_frames()
    return VnpyAlphaCalculator(
        original_market if market is None else market,
        original_labels if labels is None else labels,
        train_end=datetime(2026, 1, 8), warmup_bars=1, min_assets=4, min_days=3, **kwargs,
    )


def test_highly_correlated_zero_ic_factor_improves_combination():
    """
    @brief 验证相关性高但单独 IC 为零的因子仍可能改善组合。
    """
    calc = calculator()
    pool = SynergisticAlphaPool(calc, PoolConfig(capacity=2, ridge=1e-6))
    signal_noise, noise = Alpha("a", "open"), Alpha("b", "volume")
    a, b = calc.evaluate_alpha(signal_noise), calc.evaluate_alpha(noise)
    assert a @ b / calc.days > 0.97
    assert calc.metrics(b).mean_ic == pytest.approx(0, abs=1e-12)
    assert pool.try_add(signal_noise)["accepted"]
    before = pool.metrics.mean_ic
    proposal = pool.propose(noise)
    assert len(pool.alphas) == 1  # Proposing is not a pool mutation.
    assert proposal.accepted
    pool.commit(proposal)
    assert pool.metrics.mean_ic > 0.999
    assert pool.metrics.mean_ic > before + 0.7
    assert pool.weights[1] < 0
    assert pool.metrics.days == calc.days
    assert pool.metrics.rows == calc.sample.height
    json.dumps(pool.to_dict(), allow_nan=False)


def test_negative_predictor_gets_negative_weight_and_tied_rank_ic_is_correct():
    """
    @brief 验证负向预测因子可获负权重，并正确处理排名并列。
    """
    calc = calculator()
    pool = SynergisticAlphaPool(calc)
    assert pool.try_add(Alpha("negative", "0 - high"))["accepted"]
    assert pool.weights[0] < 0
    assert pool.metrics.mean_ic == pytest.approx(1)
    assert pool.metrics.mean_rank_ic == pytest.approx(1)
    tied = calc.evaluate_alpha(Alpha("ties", "volume"))
    assert calc.metrics(tied).mean_rank_ic == pytest.approx(0)


def test_invalid_constant_and_duplicate_candidates_do_not_mutate_pool():
    """
    @brief 验证无效、恒定或重复的候选不会改变池状态。
    """
    calc = calculator()
    pool = SynergisticAlphaPool(calc)
    pool.try_add(Alpha("a", "open"))
    state = pool.alphas, pool.weights, pool.metrics, pool.version
    for alpha in (Alpha("constant", "close - close"), Alpha("invalid", "close / 0"),
                  Alpha("duplicate", "open"), Alpha("missing", "unknown")):
        assert not pool.try_add(alpha)["accepted"]
        assert (pool.alphas, pool.weights, pool.metrics, pool.version) == state
    # A bad row must not silently disappear from before/after comparison.
    frame, labels = sample_frames()
    frame = frame.with_columns(pl.when(
        (pl.col("vt_symbol") == "S0") & (pl.col("datetime") == datetime(2026, 1, 3))
    ).then(None).otherwise(pl.col("volume")).alias("volume"))
    incomplete = SynergisticAlphaPool(calculator(frame, labels))
    assert "finite" in incomplete.try_add(Alpha("bad", "volume"))["reason"]
    assert incomplete.version == 0


def test_holdout_changes_and_cross_boundary_labels_do_not_change_pool():
    """
    @brief 验证留出数据和跨边界标签不影响组合筛选。
    """
    market, labels = sample_frames()
    baseline = calculator(market, labels)
    changed_market = market.with_columns(
        pl.when(pl.col("datetime") >= datetime(2026, 1, 8))
        .then(pl.col("open") * 100).otherwise(pl.col("open")).alias("open"),
    )
    changed_labels = labels.with_columns(
        pl.when(pl.col("exit_date") >= datetime(2026, 1, 8))
        .then(-pl.col("label") * 100).otherwise(pl.col("label")).alias("label"),
    )
    modified = calculator(changed_market, changed_labels)
    assert baseline.sample.equals(modified.sample)
    assert baseline.sample["exit_date"].max() < baseline.train_end
    pools = [SynergisticAlphaPool(calc) for calc in (baseline, modified)]
    for pool in pools:
        pool.try_add(Alpha("a", "open"))
        pool.try_add(Alpha("b", "volume"))
    assert pools[0].to_dict() == pools[1].to_dict()


def test_capacity_pruning_refits_retained_weights_and_rejects_stale_proposals():
    """
    @brief 验证容量剪枝会重新拟合保留项，并拒绝过期的提案。
    """
    calc = calculator(cache_size=2)
    pool = SynergisticAlphaPool(calc, PoolConfig(capacity=1))
    pool.try_add(Alpha("a", "open"))
    stale = pool.propose(Alpha("signal", "high"))
    assert stale.accepted
    pool.commit(stale)
    assert [alpha.name for alpha in pool.alphas] == ["signal"]
    # A single normalized perfect predictor has ridge weight 1/(1+ridge).
    assert pool.weights == pytest.approx((1 / (1 + pool.config.ridge),))
    with pytest.raises(ValueError, match="stale"):
        pool.commit(stale)
    other_pool = SynergisticAlphaPool(calc)
    with pytest.raises(ValueError, match="another pool"):
        other_pool.commit(stale)
    assert not pool.try_add(Alpha("noise", "volume"))["accepted"]
    assert len(calc._cache) <= 2


@pytest.mark.parametrize("kwargs", [{"capacity": True}, {"ridge": 0}, {"ridge": float("nan")},
                                    {"min_improvement": -1}, {"min_improvement": True}])
def test_pool_config_rejects_invalid_values(kwargs):
    """
    @brief 验证无效的协同池配置会被拒绝。

    @param kwargs (dict) 可变关键字参数。
    """
    with pytest.raises(ValueError):
        PoolConfig(**kwargs)


def test_synergy_runner_uses_ga_and_exports_training_only_artifact(tmp_path, monkeypatch):
    """
    @brief 验证协同池研究调用遗传搜索并导出只依赖训练数据的结果。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    import vnpy.alpha.mining.mining_evolution as evolution_module

    market, _ = sample_frames()
    source = tmp_path / "market" / "SHSE_2026" / "dists_day_bar.parquet"
    source.parent.mkdir(parents=True)
    market.with_columns(
        pl.col("datetime").dt.strftime("%Y-%m-%d").alias("trade_date"),
        (pl.lit("SHSE.60000") + pl.col("vt_symbol").str.slice(1)).alias("symbol"),
        (pl.col("volume") * pl.col("close")).alias("amount"),
    ).drop("datetime", "vt_symbol").write_parquet(source)
    original_score = evolution_module.FitnessEvaluator.score

    def training_only(self, tree, *, holdout=False):
        """
        @brief 检查参与候选池评价的数据仅来自训练段。

        @param tree (Node)
        @param holdout (bool)
        """
        assert not holdout, "holdout must not feed pool selection"
        return original_score(self, tree)

    monkeypatch.setattr(evolution_module.FitnessEvaluator, "score", training_only)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "mode": "parquet", "time_split": {"train_fraction": 0.8},
        "genetic_search": {"enabled": True, "evolution": {
            "population_size": 4, "generations": 2, "elite_size": 1, "tournament_size": 2,
            "min_assets": 3, "min_days": 2, "period": 1, "entry_offset": 1,
        }},
        "expression_iteration": {"enabled": True, "search_space": {
            "fields": ["open", "high", "volume"], "operators": ["add", "sub"],
            "windows": [1], "max_lookback": 1,
        }},
        "parquet": {"root": str(source.parents[1]), "markets": "SHSE",
                    "start": "2026-01-01", "end": "2026-01-10"},
        "alphas": [{"name": "seed", "formula": "high"}],
    }), encoding="utf-8")
    output = run_synergy(config_path, pool_config=PoolConfig(capacity=2), output_root=tmp_path / "runs")
    artifact = json.loads((output / "pool.json").read_text(encoding="utf-8"))
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["candidate_count"] == len(artifact["updates"])
    assert len(artifact["alphas"]) <= 2
    assert artifact["label"] == {"period": 1, "entry_offset": 1}
    assert artifact["inference_ready"] is True
    assert artifact["sample"]["min_assets"] == 3
    assert artifact["sample"]["last_label_exit"] < artifact["sample"]["train_end_exclusive"]
    assert len(list(output.glob("generation_*.json"))) == 2
    # The shared search still offers the original result without a pool by default.
    from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
    from vnpy.config.config_runtime_config import load_runtime_config
    plain = evolution_module.search(
        load_runtime_config(config_path),
        EvolutionConfig(population_size=4, generations=1, elite_size=1,
                        tournament_size=2, min_assets=3, min_days=2, train_fraction=0.8),
        evaluate_holdout=False,
    )
    assert plain.pool is None
    assert plain.holdout == ()
