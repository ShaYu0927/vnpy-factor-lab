"""Rank Shanghai/Shenzhen A shares with a frozen synergistic factor pool."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from vnpy.alpha.alpha_domain import MarketFrame
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_sample_diagnostics import with_history_counts
from vnpy.alpha.mining.mining_config import positive_int
from vnpy.alpha.mining.mining_workflow import _write_json
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed


NORMALIZATION = "daily cross-section centered unit L2 norm on fixed training sample"
A_SHARE_PATTERN = r"^(SHSE\.(60|68)\d{4}|SZSE\.(00|30)\d{4})$"


@dataclass(frozen=True)
class FrozenPool:
    """Formula order, signed weights and training boundary from pool.json."""

    alphas: tuple[Alpha, ...]
    weights: tuple[float, ...]
    train_end: date
    warmup_bars: int

    @classmethod
    def from_dict(cls, payload: dict) -> FrozenPool:
        """
        @brief 加载并核验冻结因子池的排名配置。

        @param payload (dict)
        """
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("expected a schema_version=1 synergistic pool")
        if payload.get("mode") != "ga_candidate_pool_selection":
            raise ValueError("expected ga_candidate_pool_selection artifact")
        sample = payload.get("sample", {})
        if not isinstance(sample, dict) or sample.get("normalization") != NORMALIZATION:
            raise ValueError("unsupported pool normalization")
        try:
            train_end = datetime.fromisoformat(sample["train_end_exclusive"]).date()
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("pool requires train_end_exclusive") from exc
        warmup = sample.get("warmup_bars")
        positive_int("pool warmup_bars", warmup)
        records = payload.get("alphas")
        if not isinstance(records, list) or not records:
            raise ValueError("pool must contain weighted alphas")
        alphas, weights = [], []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("pool alpha must be an object")
            weight = record.get("weight")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
                raise ValueError("pool weights must be finite numbers")
            alphas.append(Alpha(record.get("name"), record.get("formula")))
            weights.append(float(weight))
        if not any(weights):
            raise ValueError("pool weights must not all be zero")
        AlphaEngine(alphas)  # Validate duplicate names, formulas and signatures.
        return cls(tuple(alphas), tuple(weights), train_end, warmup)


@dataclass(frozen=True)
class RankingResult:
    ranking: pl.DataFrame
    excluded: pl.DataFrame
    metadata: dict


def rank_market(
    market: pl.DataFrame, pool: FrozenPool, *, as_of: date | None = None,
) -> RankingResult:
    """
    @brief Use only observed history through one exact signal date; never refit.

    All factors use the same eligible cross section for centering and L2 scaling.
    Negative weights retain their training meaning. Missing current bars are not
    carried forward. Ranking scores are relative signals, not predicted returns.

    @param market (pl.DataFrame)
    @param pool (FrozenPool)
    @param as_of (date | None)
    """
    market = MarketFrame(market).frame
    required = {"open", "high", "low", "close", "volume"}
    if required - set(market.columns):
        raise ValueError("ranking requires open, high, low, close and volume")
    market = market.filter(pl.col("vt_symbol").str.contains(A_SHARE_PATTERN))
    if as_of is not None:
        market = market.filter(pl.col("datetime").dt.date() <= as_of)
    if market.is_empty():
        raise ValueError("no Shanghai/Shenzhen A-share history available")
    latest = market["datetime"].max()
    signal_date = as_of or (latest.date() if isinstance(latest, datetime) else latest)
    if signal_date < pool.train_end:
        raise ValueError("ranking date must be on or after the pool training boundary")
    current = market.filter(pl.col("datetime").dt.date() == signal_date)
    if current.is_empty():
        raise ValueError(f"no A-share bars on requested date {signal_date}")
    if current["datetime"].n_unique() != 1:
        raise ValueError("ranking requires one daily snapshot, not intraday bars")
    # Short internal names avoid collisions with price, score or index columns.
    definitions = [Alpha(f"factor_{i}", alpha.formula) for i, alpha in enumerate(pool.alphas, 1)]
    engine = AlphaEngine(definitions)
    warmup = max(pool.warmup_bars, engine.min_bars)
    counts = with_history_counts(market).filter(
        pl.col("datetime").dt.date() == signal_date,
    ).select("datetime", "vt_symbol", "history_bars")
    factors = engine.calculate(market).filter(pl.col("datetime").dt.date() == signal_date)
    current = current.select("datetime", "vt_symbol", "close", "volume", "open", "high", "low").join(
        counts, on=["datetime", "vt_symbol"], how="left",
    ).join(factors, on=["datetime", "vt_symbol"], how="left")
    price_valid = pl.all_horizontal([
        pl.col(name).is_finite() & (pl.col(name) > 0) for name in ("open", "high", "low", "close")
    ]) & (pl.col("high") >= pl.max_horizontal("open", "close", "low")) & (
        pl.col("low") <= pl.min_horizontal("open", "close", "high")
    )
    factor_names = [alpha.name for alpha in definitions]
    current = current.with_columns(
        pl.when(~price_valid.fill_null(False)).then(pl.lit("invalid_price"))
        .when(~(pl.col("volume").is_finite() & (pl.col("volume") > 0)).fill_null(True))
        .then(pl.lit("no_positive_volume"))
        .when(pl.col("history_bars") < warmup).then(pl.lit("insufficient_history"))
        .when(~pl.all_horizontal([pl.col(name).is_finite() for name in factor_names]).fill_null(False))
        .then(pl.lit("invalid_factor"))
        .otherwise(pl.lit(None, dtype=pl.String)).alias("reason"),
    )
    exclusion_columns = ["vt_symbol", "last_seen", "reason"]
    excluded = current.filter(pl.col("reason").is_not_null()).select(
        "vt_symbol", pl.col("datetime").alias("last_seen"), "reason",
    )
    missing = market.group_by("vt_symbol").agg(pl.col("datetime").max().alias("last_seen")).join(
        current.select("vt_symbol"), on="vt_symbol", how="anti",
    ).with_columns(pl.lit("missing_signal_date_bar").alias("reason"))
    excluded = pl.concat([excluded, missing.select(exclusion_columns)]).sort("vt_symbol")
    eligible = current.filter(pl.col("reason").is_null()).sort("vt_symbol").drop("reason")
    if eligible.height < 2:
        raise ValueError("fewer than two eligible stocks after price, volume, warmup and factor checks")
    score = np.zeros(eligible.height)
    details = []
    for i, (name, weight) in enumerate(zip(factor_names, pool.weights, strict=True), 1):
        values = eligible[name].to_numpy().astype(float)
        scale = float(np.max(np.abs(values)))
        centered = values / scale if scale else values.copy()
        centered -= centered.mean()
        norm = float(np.linalg.norm(centered))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError(f"constant or numerically degenerate ranking factor: {pool.alphas[i - 1].name}")
        normalized = centered / norm
        contribution = normalized * weight
        score += contribution
        details.extend([pl.Series(f"normalized_{i}", normalized), pl.Series(f"contribution_{i}", contribution)])
    if not np.isfinite(score).all() or np.ptp(score) <= 1e-12:
        raise ValueError("pool produces no finite, distinguishable ranking scores")
    ranking = eligible.with_columns(*details, pl.Series("score", score)).sort(
        ["score", "vt_symbol"], descending=[True, False],
    ).with_row_index("rank", offset=1)
    ranking = ranking.select(
        "rank", "datetime", "vt_symbol", "score", "close", "volume", "history_bars",
        *[name for i in range(1, len(definitions) + 1) for name in (f"factor_{i}", f"normalized_{i}", f"contribution_{i}")],
    )
    return RankingResult(ranking, excluded, {
        "signal_date": signal_date.isoformat(), "train_end_exclusive": pool.train_end.isoformat(),
        "warmup_bars": warmup, "history_start": market["datetime"].min().isoformat(),
        "universe": "Shanghai/Shenzhen A shares by symbol prefix: SHSE.60/68, SZSE.00/30",
        "universe_symbols": market["vt_symbol"].n_unique(), "observed_on_signal_date": current.height,
        "ranked_stocks": ranking.height, "excluded_stocks": excluded.height,
        "excluded_reasons": excluded.group_by("reason").len().sort("reason").to_dicts(),
        "normalization": "center then unit L2 on the common eligible signal-date cross section",
        "score": "sum(normalized factor * frozen signed weight); higher ranks first; not a return forecast",
        "tie_break": "equal scores ordered by vt_symbol ascending; rank is a sequential position",
        "scope": "research ranking; ST status and next-session tradability are not checked",
        "factors": [{"column": f"factor_{i}", "name": alpha.name, "formula": alpha.formula, "weight": weight}
                    for i, (alpha, weight) in enumerate(zip(pool.alphas, pool.weights, strict=True), 1)],
    })


def run_ranking(
    config_path: str | Path, pool_path: str | Path, *, as_of: date | None = None,
    top: int = 50, output_root: str | Path | None = None,
) -> Path:
    """
    @brief Read configured history and export full ranking, top N and exclusions.

    @param config_path (str | Path)
    @param pool_path (str | Path)
    @param as_of (date | None)
    @param top (int)
    @param output_root (str | Path | None)
    """
    positive_int("top", top)
    runtime = load_runtime_config(config_path)
    setting = runtime.parquet
    if setting.symbols:
        raise ValueError("full-market ranking requires parquet.symbols=null; use rank_market for a supplied subset")
    source = Path(pool_path).expanduser().resolve()
    raw_pool = source.read_bytes()
    payload = json.loads(raw_pool)
    pool = FrozenPool.from_dict(payload)
    market = ParquetDataFeed(setting.root).load_frame(
        start=setting.start, end=as_of.isoformat() if as_of else setting.end,
        symbols=None, markets=setting.markets, frequency=setting.frequency,
        # Preserve raw observed history and report current exclusions explicitly.
        skip_zero_volume=False, skip_invalid_ohlc=False,
        allow_missing_years=setting.allow_missing_years,
    )
    result = rank_market(market, pool, as_of=as_of)
    root = Path(output_root) if output_root is not None else runtime.config_dir / "../data/stock_ranking"
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(
        prefix=datetime.now(timezone.utc).strftime("ranking_%Y%m%dT%H%M%SZ_"), dir=root,
    ))
    # Preserve the exact pool used, without modifying its research lifecycle flag.
    (output / "pool.snapshot.json").write_bytes(raw_pool)
    result.ranking.write_csv(output / "ranking.csv", include_bom=True)
    result.ranking.write_parquet(output / "ranking.parquet")
    result.ranking.head(top).write_csv(output / "top.csv", include_bom=True)
    result.excluded.write_csv(output / "excluded.csv", include_bom=True)
    _write_json(output / "manifest.json", {
        "status": "complete", "mode": "frozen_pool_stock_ranking", **result.metadata,
        "pool_source": str(source), "pool_sha256": sha256(raw_pool).hexdigest(),
        "pool_training_sample": payload["sample"],
        "requested_top": top, "exported_top": min(top, result.ranking.height),
        "market_config": runtime.raw["parquet"],
        "requested_as_of": as_of.isoformat() if as_of else None,
        "read_filters": {"skip_zero_volume": False, "skip_invalid_ohlc": False},
    })
    return output


def main() -> None:
    """
    @brief 解析排名参数并运行指定交易日的股票打分。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--pool", required=True, help="Explicit path to a frozen pool.json")
    parser.add_argument("--as-of", type=date.fromisoformat, help="Exact signal date; defaults to latest within config range")
    parser.add_argument("--top", type=int, default=50)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    output = run_ranking(args.config, args.pool, as_of=args.as_of, top=args.top, output_root=args.output_root)
    metadata = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    print(f"signal_date={metadata['signal_date']}, ranked={metadata['ranked_stocks']}, excluded={metadata['excluded_stocks']}")
    for rank, symbol, score in pl.read_csv(output / "top.csv").select("rank", "vt_symbol", "score").head(10).iter_rows():
        print(f"{rank:>3}  {symbol:<12}  {score:.8f}")
    print(f"Ranking results: {output}")


if __name__ == "__main__":
    main()
