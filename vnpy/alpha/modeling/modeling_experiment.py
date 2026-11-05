"""Run the shared model workflow on existing effective factors or a frozen pool."""

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.model.model_factory import create_model
from vnpy.alpha.selection.selection_ranking import FrozenPool
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config

from .modeling_backtesting import RankingBacktestConfig
from .modeling_dataset import ChronologicalSplitter
from .modeling_workflow import AlphaModelWorkflow


def _json(path: Path, payload):
    def clean(value):
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value

    path.write_text(
        json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def demo_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Deterministic synthetic smoke data; never evidence of market performance."""
    rows, features = [], []
    rng = np.random.default_rng(42)
    prices = np.full(12, 20.0)
    for index in range(120):
        day = datetime(2025, 1, 1) + timedelta(days=index)
        for asset in range(12):
            prices[asset] *= np.exp(rng.normal(0, 0.01))
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"SHSE.{600000 + asset}",
                    "close": float(prices[asset]),
                    "volume": 100_000.0,
                }
            )
            features.append(
                {
                    "datetime": day,
                    "vt_symbol": f"SHSE.{600000 + asset}",
                    "factor_1": float(rng.normal()),
                    "factor_2": float(rng.normal()),
                }
            )
    return pl.DataFrame(features), pl.DataFrame(rows)


def run_experiment(
    config_path: str | Path,
    *,
    pool_path: str | Path | None = None,
    model_name: str | None = None,
    demo: bool = False,
    output_root: str | Path | None = None,
) -> Path:
    path = Path(config_path).expanduser().resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("config must be an object")
    raw = document.get("modeling", document)
    if not isinstance(raw, dict):
        raise ValueError("modeling config must be an object")

    def resolve(value):
        target = Path(value).expanduser()
        return (
            target.resolve()
            if target.is_absolute()
            else (path.parent / target).resolve()
        )

    root = (
        Path(output_root).expanduser().resolve()
        if output_root is not None
        else resolve(raw.get("output_root", "../data/model_experiments"))
    )
    root.mkdir(parents=True, exist_ok=True)
    output = Path(
        tempfile.mkdtemp(
            prefix=datetime.now(timezone.utc).strftime("model_%Y%m%dT%H%M%SZ_"),
            dir=root,
        )
    )
    model_config = dict(raw.get("model", {}))
    if model_name is not None:
        model_config = {"name": model_name, "parameters": {}}
    context = {
        "status": "running",
        "mode": "shared_model_workflow",
        "synthetic_demo": demo,
        "config": raw,
        "model": model_config,
        "assumptions": [
            "factors must be causal and selected using training data only",
            "validation is for selection/early stopping; test is never fitted",
            "group returns are overlapping label-horizon diagnostics, not a trading NAV",
            "backtest uses fractional shares, later close execution and configurable constant costs",
            "no automatic ST/price-limit/lot-size/corporate-action inference; supplied prices must be consistent",
            "missing held prices fail; optional can_buy/can_sell restrict trades",
        ],
    }
    _json(output / "manifest.json", context)
    try:
        factor_train_end = None
        if demo:
            factors, market = demo_frames()
        else:
            market_config = raw.get("market", {})
            if "file" in market_config:
                market_path = resolve(market_config["file"])
                market = pl.read_parquet(market_path)
                context["market_file"] = str(market_path)
            else:
                runtime_path = (
                    resolve(market_config["runtime_config"])
                    if "runtime_config" in market_config
                    else path
                )
                runtime = load_runtime_config(runtime_path)
                settings = runtime.parquet
                market = ParquetDataFeed(settings.root).load_frame(
                    start=settings.start,
                    end=settings.end,
                    symbols=settings.symbols,
                    markets=settings.markets,
                    frequency=settings.frequency,
                    skip_zero_volume=settings.skip_zero_volume,
                    skip_invalid_ohlc=settings.skip_invalid_ohlc,
                    allow_missing_years=settings.allow_missing_years,
                )
                context["market_runtime_config"] = runtime.raw
            factor_config = raw.get("factors", {})
            selected_pool = (
                Path(pool_path).expanduser().resolve()
                if pool_path is not None
                else (
                    resolve(factor_config["pool"])
                    if factor_config.get("pool")
                    else None
                )
            )
            if selected_pool is not None:
                pool_bytes = selected_pool.read_bytes()
                payload = json.loads(pool_bytes)
                pool = FrozenPool.from_dict(payload)
                factors = AlphaEngine(pool.alphas).calculate(market)
                # Respect the pool's common history requirement for all members.
                counts = (
                    market.select("datetime", "vt_symbol")
                    .sort(["vt_symbol", "datetime"])
                    .with_columns(
                        pl.col("datetime")
                        .cum_count()
                        .over("vt_symbol")
                        .alias("_history")
                    )
                )
                factors = (
                    factors.join(counts, on=["datetime", "vt_symbol"])
                    .filter(pl.col("_history") >= pool.warmup_bars)
                    .drop("_history")
                )
                factor_train_end = payload["sample"]["train_end_exclusive"]
                (output / "pool.snapshot.json").write_bytes(pool_bytes)
                context["factor_pool"] = {
                    "path": str(selected_pool),
                    "sha256": hashlib.sha256(pool_bytes).hexdigest(),
                    "reuse": "member formulas; predictive model learns its own coefficients on train",
                }
            elif factor_config.get("file"):
                factor_path = resolve(factor_config["file"])
                factors = pl.read_parquet(factor_path)
                factor_train_end = factor_config.get("train_end_exclusive")
                context["factors_file"] = str(factor_path)
            else:
                raise ValueError(
                    "provide --pool PATH, factors.pool, or factors.file for existing effective factors"
                )
        features = tuple(
            raw.get("feature_names")
            or [
                name
                for name in factors.columns
                if name not in {"datetime", "vt_symbol"}
            ]
        )
        label = raw.get("label", {})
        horizon, offset = label.get("horizon", 5), label.get("entry_offset", 1)
        backtest_raw = raw.get("backtest", {})
        backtest = (
            RankingBacktestConfig(
                **{"rebalance_every": horizon, "entry_offset": offset, **backtest_raw}
            )
            if backtest_raw is not None
            else None
        )
        parameters = dict(model_config.get("parameters", {}))
        if model_config.get("name") == "mlp":
            parameters.setdefault("input_size", len(features))
            if parameters["input_size"] != len(features):
                raise ValueError("MLP input_size must match the number of features")
        model_config["parameters"] = parameters
        model = create_model(model_config.get("name", "linear"), **parameters)
        workflow = AlphaModelWorkflow(
            features,
            horizon,
            model=model,
            entry_offset=offset,
            standardize=raw.get("standardize", True),
            splitter=ChronologicalSplitter(**raw.get("split", {})),
            backtest_config=backtest,
            **raw.get("evaluation", {}),
        )
        result = workflow.run_frames(factors, market, factor_train_end=factor_train_end)
        context["factor_selection_boundary_verified"] = factor_train_end is not None
        result.artifact.metadata.update(model=model_config, source=context)
        _json(output / "split.json", result.split.metadata)
        metrics = {
            name: evaluation.metrics for name, evaluation in result.evaluations.items()
        }
        if result.backtest is not None:
            metrics["backtest"] = result.backtest.metrics
            result.backtest.daily.write_csv(output / "portfolio_daily.csv")
            result.backtest.trades.write_csv(output / "trades.csv")
        _json(output / "metrics.json", metrics)
        for name, frame in result.prediction_frames.items():
            frame.write_parquet(output / f"predictions_{name}.parquet")
        for name, evaluation in result.evaluations.items():
            evaluation.daily_ic.write_csv(output / f"daily_ic_{name}.csv")
            evaluation.group_returns.write_csv(output / f"group_returns_{name}.csv")
        pl.DataFrame(
            [asdict(item) for item in result.predictions],
            schema={
                "trade_date": pl.Date,
                "symbol": pl.String,
                "predicted_return": pl.Float64,
                "rank": pl.Int64,
            },
        ).write_csv(output / "latest_ranking.csv")
        context.update(
            status="complete",
            feature_names=features,
            training_info=result.artifact.metadata["training_info"],
            rows={
                "market": market.height,
                "factors": factors.height,
                "train": result.split.train.height,
                "valid": result.split.valid.height,
                "test": result.split.test.height,
            },
            metrics=metrics,
        )
        result.artifact.save(output / "model.pkl")
    except Exception as exc:
        context.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _json(output / "manifest.json", context)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--pool", help="Existing pool.json; no factor search is run")
    parser.add_argument(
        "--model",
        choices=["linear", "lasso", "ridge", "random_forest", "lightgbm", "mlp"],
    )
    parser.add_argument(
        "--demo", action="store_true", help="Use deterministic synthetic data"
    )
    parser.add_argument("--output-root")
    args = parser.parse_args()
    output = run_experiment(
        args.config,
        pool_path=args.pool,
        model_name=args.model,
        demo=args.demo,
        output_root=args.output_root,
    )
    print(f"Model experiment: {output}")


if __name__ == "__main__":
    main()
