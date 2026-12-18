"""Read the A-share downloader's per-symbol daily files."""
from datetime import datetime
from pathlib import Path
import re

import polars as pl


def load_downloader_frame(root: Path, start: datetime, end: datetime, symbols, markets, skip_zero_volume: bool, skip_invalid_ohlc: bool) -> pl.DataFrame:
    """
    @brief 将指定范围内的下载器日线文件读为统一行情表。

    @param root (Path)
    @param start (datetime)
    @param end (datetime)
    @param symbols (str | Iterable[str] | None)
    @param markets (str | Iterable[str] | None)
    @param skip_zero_volume (bool)
    @param skip_invalid_ohlc (bool)
    """
    from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed

    requested = ParquetDataFeed._normalize_values(symbols)
    selected_markets = ParquetDataFeed._resolve_markets(requested, markets)
    suffixes = {"SH": "SHSE", "SZ": "SZSE"}
    files = {}
    # Downloader stores can put symbol files directly in raw/, while older
    # exports group them by provider under raw/<provider>/.
    paths = list(root.glob("*.parquet")) + list(root.glob("*/*.parquet"))
    for path in sorted(paths):
        match = re.fullmatch(r"(\d{6})\.(SH|SZ)", path.stem.upper())
        if not match:
            continue
        symbol = f"{suffixes[match.group(2)]}.{match.group(1)}"
        if symbol.split('.')[0] not in selected_markets or (requested and symbol not in requested):
            continue
        if symbol in files:
            raise ValueError(f"multiple downloader files for {symbol}: {files[symbol]} and {path}")
        files[symbol] = path
    missing = sorted(set(requested) - files.keys())
    if missing:
        raise FileNotFoundError(f"downloader files missing for: {', '.join(missing)}")
    if not files:
        raise FileNotFoundError(f"no matching downloader files under {root}")

    frames = []
    required = {"date", "symbol", "open", "high", "low", "close", "volume", "amount"}
    for symbol, path in files.items():
        frame = pl.read_parquet(path)
        if missing_columns := required - set(frame.columns):
            raise ValueError(f"{path} missing columns: {sorted(missing_columns)}")
        expected = f"{symbol.split('.')[1]}.{'SH' if symbol.startswith('SHSE.') else 'SZ'}"
        if frame.filter(pl.col("symbol").is_null() | (pl.col("symbol") != expected)).height:
            raise ValueError(f"symbol values do not match filename: {path}")
        frame = frame.with_columns(pl.col("date").cast(pl.Date, strict=True))
        if frame["date"].null_count() or frame.select(pl.col("date").is_duplicated().any()).item():
            raise ValueError(f"null or duplicate dates in {path}")
        frame = frame.filter(pl.col("date").is_between(start.date(), end.date()), pl.col("close").is_not_null())
        if skip_zero_volume:
            frame = frame.filter(pl.col("volume") > 0)
        if skip_invalid_ohlc:
            frame = frame.filter(pl.col("high") >= pl.col("low"),
                                 pl.col("open").is_between(pl.col("low"), pl.col("high")),
                                 pl.col("close").is_between(pl.col("low"), pl.col("high")))
        frames.append(frame.select(
            pl.col("date").cast(pl.Datetime("us")).dt.replace_time_zone("Asia/Shanghai").alias("datetime"),
            pl.lit(symbol).alias("vt_symbol"),
            *[pl.col(col).cast(pl.Float64) for col in ("open", "high", "low", "close", "volume", "amount")],
            pl.lit(str(path)).alias("source_file"),
        ))
    return pl.concat(frames).sort(["vt_symbol", "datetime"])
