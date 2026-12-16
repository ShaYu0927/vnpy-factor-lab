"""Run the single-stock training baseline independently of GP search."""

import argparse
from datetime import datetime, timedelta
from functools import partial
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from vnpy.alpha.dataset.dataset_time_series import WindowSpec
from vnpy.alpha.model.model_factory import create_time_series_model
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from .modeling_time_series import TimeSeriesWorkflow


def demo_market() -> pl.DataFrame:
    rng = np.random.default_rng(42)
    n = 240
    close = 10 * np.exp(rng.normal(0, 0.01, n).cumsum())
    opening = np.r_[10, close[:-1]]
    volume = rng.integers(100_000, 200_000, n)
    return pl.DataFrame({
        "datetime": [datetime(2025, 1, 1) + timedelta(days=i) for i in range(n)],
        "vt_symbol": ["DEMO"] * n, "open": opening, "close": close,
        "high": np.maximum(opening, close) * 1.01, "low": np.minimum(opening, close) * 0.99,
        "volume": volume, "amount": volume * (opening + close) / 2,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--symbol", help="One vt_symbol, e.g. SHSE.600000")
    parser.add_argument("--config", type=Path, default=DEFAULT_RUNTIME_CONFIG)
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=Path("data/time_series"))
    args = parser.parse_args()
    spec = WindowSpec(args.lookback, args.horizon)
    if args.demo:
        frame = demo_market()
    else:
        settings = load_runtime_config(args.config).parquet
        frame = ParquetDataFeed(settings.root).load_frame(
            start=settings.start, end=settings.end, symbols=[args.symbol],
            markets=settings.markets, frequency=settings.frequency,
            skip_zero_volume=settings.skip_zero_volume, skip_invalid_ohlc=settings.skip_invalid_ohlc,
            allow_missing_years=settings.allow_missing_years,
        )
    workflow = TimeSeriesWorkflow(partial(create_time_series_model, "ridge"), spec)
    result = workflow.run(frame)
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="series_", dir=args.output_root))
    result.artifact.save(output / "model.pkl")
    result.predictions.write_csv(output / "predictions.csv")
    summary = {
        "symbol": result.artifact.symbol, "synthetic": args.demo, "model": "ridge",
        "lookback": spec.lookback, "horizon": spec.horizon, "fields": spec.fields,
        "sample_counts": result.sample_counts, "test_mae": result.mae,
        "first_test_target": result.predictions["datetime"][0].isoformat(),
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(output.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
