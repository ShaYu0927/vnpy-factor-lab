"""Exercise frozen pool normalization, event synchronization and strategy delivery."""

from copy import deepcopy
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from vnpy.alpha.alpha_engine import AlphaEngine, AlphaSampleCache
from vnpy.alpha.alpha_normalization import POOL_NORMALIZATION
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.alpha.mining.mining_calculator import VnpyAlphaCalculator
from vnpy.alpha.mining.mining_pool import PoolConfig
from vnpy.alpha.mining.mining_synergy import run_synergy
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.config.config_runtime_config import load_runtime_config
from vnpy.datafeed.datafeed_data_bar_cache import BarCache
from vnpy.datafeed.datafeed_data_model import MarketBar
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.factor.factor_pool_runtime import parse_factor_pool_config
from vnpy.factor.factor_realtime_service import RealtimeAlphaService
from vnpy.replay.replay_parquet import ParquetReplay
from vnpy.strategy.strategy_template import StrategyTemplate


SYMBOLS = tuple(f"SHSE.{600000 + i}" for i in range(4))


def payload():
    """
    @brief 构造冻结因子池的测试配置。
    """
    return {
        "schema_version": 1, "mode": "ga_candidate_pool_selection", "version": 2,
        "inference_ready": False,  # Existing research artifacts remain loadable.
        "sample": {"normalization": POOL_NORMALIZATION, "warmup_bars": 2, "min_assets": 3,
                   "train_end_exclusive": "2026-01-03T00:00:00+08:00"},
        "alphas": [{"name": "price", "formula": "close", "weight": -0.4},
                   {"name": "ratio", "formula": "close / volume", "weight": 0.7}],
    }


def frozen(value=None):
    """
    @brief 从测试配置创建冻结因子池。

    @param value (dict | None)
    """
    return FrozenAlphaPool.from_bytes(json.dumps(payload() if value is None else value).encode())


def bars(day):
    """
    @brief 生成供回放的测试行情。

    @param day (int)
    """
    at = datetime(2026, 1, day)
    return [MarketBar(symbol=symbol, bob=at, open=10 + i + day, high=11 + i + day,
                      low=9 + i + day, close=10 + i + day, volume=[100, 500, 200, 700][i], frequency="1d")
            for i, symbol in enumerate(SYMBOLS)]


def service(pool=None):
    """
    @brief 构建冻结因子回放使用的因子服务。

    @param pool (FrozenAlphaPool | None)
    """
    return RealtimeAlphaService(
        BarCache(maxlen=3), AlphaSampleCache(), frequency="1d", universe=SYMBOLS,
        factor_pool=pool or frozen(), pool_factor_name="combined",
    )


def test_research_and_runtime_normalization_match_on_identical_cross_sections():
    """
    @brief 验证研究和在线计算对同一横截面得到相同的归一化结果。
    """
    engine = service()
    market = engine.alpha_engine.from_bars({symbol: [bars(day)[i] for day in range(1, 7)]
                                           for i, symbol in enumerate(SYMBOLS)})
    labels = market.select("datetime", "vt_symbol", pl.col("close").alias("label")).with_columns(
        (pl.col("datetime") + timedelta(days=1)).alias("exit_date"),
    )
    calc = VnpyAlphaCalculator(market, labels, train_end=datetime(2026, 1, 8),
                               warmup_bars=2, min_assets=3, min_days=2)
    expected = sum(weight * calc.evaluate_alpha(alpha)
                   for alpha, weight in zip(engine.factor_pool.alphas, engine.factor_pool.weights, strict=True))
    by_key = {(row["datetime"], row["vt_symbol"]): score
              for row, score in zip(calc.sample.iter_rows(named=True), expected, strict=True)}
    assert engine.on_bars(bars(1)) == []
    assert engine.on_bars(bars(2)) == []  # Complete history remains before the boundary.
    for day in range(3, 7):
        current = bars(day)
        assert engine.on_bars(current[:2]) == []
        assert engine.latest_samples == []
        samples = engine.on_bars(current[2:])
        assert len(samples) == 4
        for sample in samples:
            assert sample.features["combined"] == pytest.approx(by_key[sample.datetime, sample.symbol])
        assert {value.factor_name for value in engine.latest_batch_result.values} == {"price", "ratio", "combined"}
    assert engine.pool_counts == {"warmup": 1, "training_history": 1, "published": 4}
    assert engine.sample_cache.get_latest(SYMBOLS[0]).features["combined"] == samples[0].features["combined"]
    with pytest.raises(ValueError, match="completed"):
        engine.on_bars(bars(6))
    with pytest.raises(ValueError, match="out-of-order"):
        engine.on_bars(bars(5))


def test_incomplete_and_invalid_sections_never_publish_partial_or_stale_combinations():
    """
    @brief 验证不完整或无效的截面不会发布部分结果或旧结果。
    """
    engine = service()
    engine.on_bars(bars(1))
    engine.on_bars(bars(2))
    assert len(engine.on_bars(bars(3))) == 4
    assert engine.on_bars(bars(4)[:3]) == []
    engine.finish_timestamp(datetime(2026, 1, 4))
    assert engine.pool_status["status"] == "incomplete_cross_section"
    assert SYMBOLS[-1] in engine.pool_status["reason"]
    assert engine.sample_cache.get_latest(SYMBOLS[-1]).datetime == datetime(2026, 1, 3)
    invalid = bars(5)
    invalid[0].volume = 0
    assert engine.on_bars(invalid) == []
    assert engine.latest_batch_result.values == []
    assert engine.pool_status["status"] == "invalid_cross_section"
    assert len(engine.on_bars(bars(6))) == 4
    assert engine.pool_counts["published"] == 2
    assert engine.pool_counts["incomplete_cross_section"] == 1
    assert engine.pool_counts["invalid_cross_section"] == 1


def test_constant_factors_fail_the_whole_section_and_unchecked_cache_access_is_rejected():
    """
    @brief 验证常量因子使截面计算失败，并拒绝未校验的缓存访问。
    """
    value = payload()
    value["alphas"][1]["formula"] = "close - close"
    engine = service(frozen(value))
    for day in range(1, 4):
        assert engine.on_bars(bars(day)) == []
    assert engine.pool_status["status"] == "invalid_cross_section"
    assert "constant" in engine.pool_status["reason"]
    with pytest.raises(ValueError, match="synchronized"):
        engine.calculate_latest_cross_section(SYMBOLS)


@pytest.mark.parametrize("change", [
    lambda p: p["sample"].update(normalization="zscore"),
    lambda p: p["sample"].update(warmup_bars=0),
    lambda p: p["sample"].update(train_end_exclusive="bad"),
    lambda p: p["sample"].update(train_end_exclusive="2026-01-03T12:00:00+08:00"),
    lambda p: p["alphas"][0].update(weight=float("inf")),
    lambda p: p["alphas"][0].update(weight=True),
    lambda p: p["alphas"][1].update(name="price"),
    lambda p: p["alphas"][0].update(formula="Mean(close, 10)"),
])
def test_incompatible_frozen_pool_fails_before_replay(change):
    """
    @brief 验证不兼容的冻结因子池在开始回放前失败。

    @param change (Callable[[dict], None])
    """
    value = payload()
    change(value)
    with pytest.raises(ValueError):
        frozen(value)


@pytest.mark.parametrize("options", [
    {"universe": None}, {"frequency": "60s"}, {"pool_factor_name": "price"},
    {"optional_names": ["price"]},
])
def test_pool_service_rejects_ambiguous_configuration(options):
    """
    @brief 验证因子服务拒绝含义冲突的池配置。

    @param options (dict)
    """
    defaults = {"frequency": "1d", "universe": SYMBOLS, "factor_pool": frozen()}
    defaults.update(options)
    with pytest.raises(ValueError):
        RealtimeAlphaService(BarCache(maxlen=3), AlphaSampleCache(), **defaults)


def write_runtime(tmp_path):
    """
    @brief 写入因子池回放所需的应用配置。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    source = tmp_path / "market" / "SHSE_2026" / "dists_day_bar.parquet"
    source.parent.mkdir(parents=True)
    rows = []
    for day in range(16):
        for asset, symbol in enumerate(SYMBOLS):
            close = (20 + asset) * (1 + 0.005 * (asset + 1)) ** day
            rows.append({"trade_date": (datetime(2026, 1, 1) + timedelta(days=day)).date().isoformat(),
                         "symbol": symbol, "open": close * .99, "high": close * 1.02,
                         "low": close * .98, "close": close, "volume": float(100 + asset * 15 + day * (asset + 1)),
                         "amount": close * (100 + asset * 15 + day * (asset + 1))})
    pl.DataFrame(rows).write_parquet(source)
    config = {
        "mode": "parquet", "time_split": {"train_fraction": .7},
        "parquet": {"root": str(source.parents[1]), "markets": "SHSE", "symbols": ",".join(SYMBOLS),
                    "start": "2026-01-01", "end": "2026-01-16", "batch_size": 2},
        "alphas": [{"name": "seed", "formula": "close"}],
        "genetic_search": {"enabled": True, "evolution": {
            "population_size": 4, "generations": 2, "elite_size": 1, "tournament_size": 2,
            "min_assets": 3, "min_days": 2,
        }},
        "expression_iteration": {"enabled": True, "search_space": {
            "fields": ["close", "volume"], "operators": ["add", "sub", "Mean"],
            "windows": [1, 3], "max_lookback": 3,
        }},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return config_path, config, source


def test_real_ga_pool_exports_replays_and_reaches_a_subscribed_strategy(tmp_path, monkeypatch):
    """
    @brief 验证搜索得到的因子池可导出并在回放中送达订阅策略。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    config_path, config, _ = write_runtime(tmp_path)
    output = run_synergy(config_path, pool_config=PoolConfig(capacity=2), output_root=tmp_path / "search")
    pool_path = output / "pool.json"
    initial = pool_path.read_bytes()
    pool = FrozenAlphaPool.load(pool_path)
    config["genetic_search"]["enabled"] = False
    config["expression_iteration"]["enabled"] = False
    config["factor_pool"] = {"enabled": True, "path": str(pool_path), "name": "pool_signal", "output_root": "replays"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    received = []

    class Probe(StrategyTemplate):
        def on_factor(self, context, sample, factor_result=None):
            """
            @brief 记录测试策略收到的因子事件。

            @param context (StrategyContext)
            @param sample (AlphaSample)
            @param factor_result (FactorBatchResult | None)
            """
            received.append(sample)
            assert "pool_signal" in {value.factor_name for value in factor_result.values}
            return []

    original_register = ParquetReplay.register_strategy_module

    def register(self):
        """
        @brief 将测试策略注册到回放引擎。
        """
        original_register(self)
        self.module_engine.get_context("strategy").set_config("strategies", [
            {"name": "probe", "class": Probe, "factors": ["pool_signal"]},
        ])

    monkeypatch.setattr(ParquetReplay, "register_strategy_module", register)

    def no_refit(*args, **kwargs):
        """
        @brief 在回放意外重新拟合因子池时让测试失败。

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        raise AssertionError("frozen factor replay must never fit weights")

    monkeypatch.setattr(np.linalg, "solve", no_refit)
    runtime = load_runtime_config(config_path)
    assert runtime.options.factor_pool is not None
    assert runtime.options.factor_pool.path == pool_path
    assert runtime.options.factor_pool.output_root == tmp_path / "replays"

    def no_reparse(*args, **kwargs):
        """
        @brief 在回放意外重新解析公式时让测试失败。

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        pytest.fail("pool configuration should already be parsed before replay")

    monkeypatch.setattr("vnpy.config.config_runtime_config.parse_factor_pool_config", no_reparse)
    with ApplicationRuntime() as app:
        first = app.run(runtime)
        assert first["replay"]["factor_samples"] == first["replay"]["strategy_samples"] == len(received)
        assert len(received) > 0
        assert all(sample.datetime.date() >= pool.train_end for sample in received)
        assert not app.module_engine.is_module_started("factor")
        assert pool_path.read_bytes() == initial
        manifest_path = Path(first["factor_pool"]["output"]) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == "complete"
        assert first["factor_pool"]["pool_id"] == pool.identifier
        assert (manifest_path.parent / "pool.snapshot.json").read_bytes() == initial

        market = ParquetDataFeed(runtime.parquet.root).load_frame(
            start=runtime.parquet.start, end=runtime.parquet.end, symbols=runtime.parquet.symbols, markets="SHSE",
        )
        factors = AlphaEngine(pool.alphas).calculate(market)
        for at in {sample.datetime for sample in received}:
            section = factors.filter(pl.col("datetime") == at).sort("vt_symbol")
            expected = np.zeros(len(SYMBOLS))
            for alpha, weight in zip(pool.alphas, pool.weights, strict=True):
                values = section[alpha.name].to_numpy()
                centered = values - values.mean()
                expected += weight * centered / np.linalg.norm(centered)
            actual = sorted((sample for sample in received if sample.datetime == at), key=lambda sample: sample.symbol)
            np.testing.assert_allclose([sample.features["pool_signal"] for sample in actual], expected, atol=1e-12)

        # A later run loads a new snapshot; no old weights or factor cache survive.
        previous = {(sample.datetime, sample.symbol): sample.features["pool_signal"] for sample in received}
        changed = json.loads(initial)
        for member in changed["alphas"]:
            member["weight"] *= -1
        changed["version"] += 1
        pool_path.write_text(json.dumps(changed), encoding="utf-8")
        received.clear()
        second = app.run(runtime)
        assert second["factor_pool"]["pool_id"] != first["factor_pool"]["pool_id"]
        assert second["factor_pool"]["output"] != first["factor_pool"]["output"]
        for sample in received:
            assert sample.features["pool_signal"] == pytest.approx(-previous[sample.datetime, sample.symbol])


def test_missing_last_snapshot_is_reported_and_other_workflows_remain_disabled(tmp_path):
    """
    @brief 验证缺少最后一个截面时记录原因，且其他工作流保持禁用。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    config_path, config, source = write_runtime(tmp_path)
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(payload()), encoding="utf-8")
    config["genetic_search"]["enabled"] = False
    config["expression_iteration"]["enabled"] = False
    config["factor_pool"] = {"enabled": True, "path": "pool.json", "output_root": "replays"}
    pl.read_parquet(source).filter(~(
        (pl.col("trade_date") == "2026-01-16") & (pl.col("symbol") == SYMBOLS[-1])
    )).write_parquet(source)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with ApplicationRuntime() as app:
        result = app.run(load_runtime_config(config_path))
    assert result["replay"]["factor_pool"]["sections"]["incomplete_cross_section"] == 1
    assert result["replay"]["factor_pool"]["last_section"]["status"] == "incomplete_cross_section"
    for branch in ("genetic_search", "expression_iteration", "factor_evaluation", "history_batch", "parquet_import"):
        invalid = deepcopy(config)
        invalid[branch] = {"enabled": True}
        config_path.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            load_runtime_config(config_path)


@pytest.mark.parametrize("options", [
    {"enabled": "yes"}, {"enabled": True}, {"enabled": True, "path": "pool.json", "name": "bad name"},
    {"enabled": True, "path": "pool.json", "unexpected": 1},
])
def test_invalid_pool_options_are_rejected(options, tmp_path):
    """
    @brief 验证无效的因子池选项会被拒绝。

    @param options (dict)
    @param tmp_path (Path) pytest 提供的临时目录。
    """
    with pytest.raises(ValueError):
        parse_factor_pool_config(options, tmp_path)
