"""Verify frozen signed scores, the eligible universe and point-in-time ranks."""

from copy import deepcopy
from datetime import date, datetime, timedelta
import json

import numpy as np
import polars as pl
import pytest

from vnpy.alpha.selection.selection_ranking import FrozenPool, NORMALIZATION, rank_market, run_ranking


def pool_payload():
    """
    @brief 生成用于股票打分测试的冻结因子池配置。
    """
    return {
        "schema_version": 1, "mode": "ga_candidate_pool_selection", "inference_ready": False,
        "sample": {"normalization": NORMALIZATION, "warmup_bars": 2,
                   "train_end_exclusive": "2026-01-03T00:00:00+08:00"},
        "alphas": [{"name": "price", "formula": "open", "weight": -0.4},
                   {"name": "liquidity", "formula": "volume", "weight": 0.7}],
    }


def market_frame():
    """
    @brief 构造覆盖不同股票和交易日的样本行情。
    """
    rows = []
    symbols = ["SHSE.600001", "SHSE.600002", "SHSE.688001", "SZSE.000001", "SZSE.300001", "SHSE.510300"]
    for day in range(6):
        for asset, symbol in enumerate(symbols):
            price = float(10 + asset * 3 + day)
            rows.append({
                "datetime": datetime(2026, 1, 1) + timedelta(days=day), "vt_symbol": symbol,
                "open": price, "high": price + 1, "low": price - 1, "close": price + 0.5,
                "volume": float([100, 500, 200, 500, 300, 1e9][asset]),
            })
    return pl.DataFrame(rows)


def test_signed_pool_scores_match_manual_common_cross_section_and_contributions():
    """
    @brief 验证带符号的组合评分及分项贡献与手工计算一致。
    """
    frame = market_frame()
    payload = pool_payload()
    before = deepcopy(payload)
    result = rank_market(frame, FrozenPool.from_dict(payload))
    assert payload == before  # No refit or lifecycle changes.
    eligible = frame.filter(
        (pl.col("datetime") == datetime(2026, 1, 6)) & (pl.col("vt_symbol") != "SHSE.510300"),
    ).sort("vt_symbol")
    expected = np.zeros(eligible.height)
    for field, weight in (("open", -0.4), ("volume", 0.7)):
        values = eligible[field].to_numpy()
        values = values - values.mean()
        expected += weight * values / np.linalg.norm(values)
    aligned = result.ranking.sort("vt_symbol")
    np.testing.assert_allclose(aligned["score"].to_numpy(), expected)
    np.testing.assert_allclose(
        aligned["score"].to_numpy(), (aligned["contribution_1"] + aligned["contribution_2"]).to_numpy(),
    )
    assert result.ranking["score"].is_sorted(descending=True)
    assert result.ranking["rank"].to_list() == [1, 2, 3, 4, 5]
    assert result.metadata["universe_symbols"] == 5


def test_requested_date_ignores_future_values_and_future_symbols():
    """
    @brief 验证指定日期的股票排名不会读取未来数据或股票。
    """
    frame = market_frame()
    pool = FrozenPool.from_dict(pool_payload())
    baseline = rank_market(frame, pool, as_of=date(2026, 1, 5))
    changed = frame.with_columns(
        pl.when(pl.col("datetime") > datetime(2026, 1, 5)).then(1e8).otherwise(pl.col("open")).alias("open"),
    )
    future_stock = frame.filter(pl.col("datetime") == datetime(2026, 1, 6)).head(1).with_columns(
        pl.lit("SZSE.301999").alias("vt_symbol"),
    )
    modified = rank_market(pl.concat([changed, future_stock]), pool, as_of=date(2026, 1, 5))
    assert baseline.ranking.equals(modified.ranking)
    assert baseline.excluded.equals(modified.excluded)
    assert baseline.metadata == modified.metadata


def test_missing_bars_zero_volume_warmup_and_invalid_factors_are_reported():
    """
    @brief 验证缺失行情、零成交量、预热不足及无效因子均有对应记录。
    """
    frame = market_frame().filter(~(
        (pl.col("datetime") == datetime(2026, 1, 6)) & (pl.col("vt_symbol") == "SHSE.600001")
    )).with_columns(
        pl.when((pl.col("datetime") == datetime(2026, 1, 6)) & (pl.col("vt_symbol") == "SHSE.600002"))
        .then(0).otherwise(pl.col("volume")).alias("volume"),
    )
    new_stock = frame.filter(pl.col("vt_symbol") == "SZSE.300001").tail(1).with_columns(
        pl.lit("SZSE.301888").alias("vt_symbol"),
    )
    bad_factor = new_stock.with_columns(pl.lit("SHSE.603888").alias("vt_symbol"))
    bad_factor = pl.concat([
        bad_factor.with_columns(pl.lit(datetime(2026, 1, 5)).alias("datetime")), bad_factor,
    ]).with_columns(pl.lit(float("nan")).alias("volume"))
    # A factor can be invalid even when all OHLC and volume checks pass.
    payload = pool_payload()
    payload["alphas"].append({"name": "singularity", "formula": "1 / (open - 27)", "weight": 0.1})
    frame = pl.concat([frame, new_stock, bad_factor])
    result = rank_market(frame, FrozenPool.from_dict(payload))
    reasons = dict(result.excluded.select("vt_symbol", "reason").iter_rows())
    assert reasons["SHSE.600001"] == "missing_signal_date_bar"
    assert reasons["SHSE.600002"] == "no_positive_volume"
    assert reasons["SZSE.301888"] == "insufficient_history"
    assert reasons["SHSE.603888"] == "no_positive_volume"
    assert reasons["SZSE.300001"] == "invalid_factor"
    assert result.ranking.height == 2
    assert result.metadata["universe_symbols"] == result.ranking.height + result.excluded.height


def test_ties_are_deterministic_and_date_columns_are_supported():
    """
    @brief 验证排名并列时结果可复现，并支持日期类型字段。
    """
    frame = market_frame().with_columns(pl.col("datetime").dt.date())
    payload = pool_payload()
    payload["alphas"] = [{"name": "ties", "formula": "volume", "weight": 1}]
    result = rank_market(frame, FrozenPool.from_dict(payload))
    assert result.ranking["vt_symbol"].head(2).to_list() == ["SHSE.600002", "SZSE.000001"]
    assert result.metadata["signal_date"] == "2026-01-06"


def test_training_dates_missing_dates_and_constant_factors_fail_explicitly():
    """
    @brief 验证训练期排名、缺失日期和常量因子有明确错误。
    """
    frame = market_frame()
    pool = FrozenPool.from_dict(pool_payload())
    with pytest.raises(ValueError, match="training boundary"):
        rank_market(frame, pool, as_of=date(2026, 1, 2))
    with pytest.raises(ValueError, match="requested date"):
        rank_market(frame, pool, as_of=date(2026, 1, 7))
    payload = pool_payload()
    payload["alphas"][0]["formula"] = "close - close"
    with pytest.raises(ValueError, match="constant"):
        rank_market(frame, FrozenPool.from_dict(payload))


@pytest.mark.parametrize("change", [
    lambda p: p["alphas"][0].update(weight=float("nan")),
    lambda p: p["alphas"][0].update(weight=True),
    lambda p: p["sample"].update(normalization="rank percentile"),
    lambda p: p["sample"].update(warmup_bars=0),
    lambda p: p.update(alphas=[]),
])
def test_incompatible_pool_is_rejected(change):
    """
    @brief 验证不兼容的冻结因子池会被拒绝。

    @param change (Callable[[dict], None])
    """
    payload = pool_payload()
    change(payload)
    with pytest.raises(ValueError):
        FrozenPool.from_dict(payload)


def test_cli_workflow_exports_reproducible_full_ranking_and_top_n(tmp_path):
    """
    @brief 验证命令行导出可复现的完整排名和前 N 名。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    frame = market_frame()
    source = tmp_path / "market" / "SHSE_2026" / "dists_day_bar.parquet"
    source.parent.mkdir(parents=True)
    frame.filter(pl.col("vt_symbol").str.starts_with("SHSE")).with_columns(
        pl.col("datetime").dt.strftime("%Y-%m-%d").alias("trade_date"),
        pl.col("vt_symbol").alias("symbol"),
    ).drop("datetime", "vt_symbol").write_parquet(source)
    config = {"mode": "parquet", "parquet": {"root": str(source.parents[1]), "markets": "SHSE",
              "start": "2026-01-01", "end": "2026-01-04", "symbols": None}}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    pool_path = tmp_path / "pool.json"
    pool_path.write_text(json.dumps(pool_payload()), encoding="utf-8")
    original = pool_path.read_bytes()
    output = run_ranking(config_path, pool_path, as_of=date(2026, 1, 5), top=2, output_root=tmp_path / "runs")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    ranking = pl.read_parquet(output / "ranking.parquet")
    assert manifest["signal_date"] == "2026-01-05"  # Explicit date overrides config end.
    assert manifest["ranked_stocks"] == ranking.height == 3
    assert pl.read_csv(output / "top.csv")["vt_symbol"].to_list() == ranking.head(2)["vt_symbol"].to_list()
    assert (output / "pool.snapshot.json").read_bytes() == pool_path.read_bytes() == original
    assert manifest["exported_top"] == 2
    assert manifest["read_filters"] == {"skip_zero_volume": False, "skip_invalid_ohlc": False}
    config["parquet"]["symbols"] = "SHSE.600001"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="full-market"):
        run_ranking(config_path, pool_path, output_root=tmp_path / "runs")
