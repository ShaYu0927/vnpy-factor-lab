from datetime import date

import polars as pl
import pytest

from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed


def write_stock(root, source, symbol, dates):
    """
    @brief 写入单只测试股票的下载器行情数据。

    @param root (Path)
    @param source (str)
    @param symbol (str)
    @param dates (Sequence[date | datetime])
    """
    path = root / "raw" / source / f"{symbol}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"date": dates, "symbol": [symbol] * len(dates),
                  "open": [10.] * len(dates), "high": [11.] * len(dates),
                  "low": [9.] * len(dates), "close": [10.] * len(dates),
                  "volume": [100.] * len(dates), "amount": [1000.] * len(dates)}).write_parquet(path)


def test_downloader_frame_and_replay(tmp_path):
    """
    @brief 验证下载器行情可以读成表并用于事件回放。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    write_stock(tmp_path, "eastmoney", "600000.SH", [date(2026, 5, 1), date(2026, 5, 4)])
    write_stock(tmp_path, "tencent", "600004.SH", [date(2026, 5, 1), date(2026, 5, 4)])
    feed = ParquetDataFeed(tmp_path)
    options = dict(start="2026-05-04", end="2026-05-04 23:59:59",
                   symbols="SHSE.600000,SHSE.600004", markets="SHSE,SZSE")
    frame = feed.load_frame(**options)
    bars = list(feed.iter_history(**options))
    assert frame.height == 2
    assert frame["vt_symbol"].to_list() == ["SHSE.600000", "SHSE.600004"]
    assert [bar.symbol for bar in bars] == frame["vt_symbol"].to_list()
    assert bars[0].bob.date() == date(2026, 5, 4)
    assert bars[0].volume == 100


def test_downloader_direct_raw_files(tmp_path):
    """
    @brief 验证直接从下载器原始文件读取行情。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    write_stock(tmp_path, "provider", "600000.SH", [date(2026, 5, 1)])
    (tmp_path / "raw" / "provider" / "600000.SH.parquet").rename(
        tmp_path / "raw" / "600000.SH.parquet"
    )
    feed = ParquetDataFeed(tmp_path)
    frame = feed.load_frame(start="2026-01-01", end="2026-12-31", symbols="SHSE.600000")
    assert frame.height == 1
    assert list(feed.iter_history(start="2026-01-01", end="2026-12-31", symbols="SHSE.600000"))[0].symbol == "SHSE.600000"


def test_downloader_missing_and_ambiguous_files(tmp_path):
    """
    @brief 验证缺失文件和文件匹配不唯一的错误处理。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    write_stock(tmp_path, "eastmoney", "600000.SH", [date(2026, 5, 1)])
    feed = ParquetDataFeed(tmp_path)
    with pytest.raises(FileNotFoundError, match="SHSE.600004"):
        feed.load_frame(start="2026-01-01", end="2026-12-31", symbols="SHSE.600004")
    write_stock(tmp_path, "tencent", "600000.SH", [date(2026, 5, 1)])
    with pytest.raises(ValueError, match="multiple downloader files"):
        feed.load_frame(start="2026-01-01", end="2026-12-31", symbols="SHSE.600000")
