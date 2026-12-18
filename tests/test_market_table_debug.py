import csv
from datetime import datetime, timedelta
from io import StringIO
import sys

import polars as pl
import pytest

from vnpy.common.common_logger import print_market_table as print_global_market
from vnpy.config.config_runtime_config import ParquetConfig
from vnpy.datafeed.datafeed_data_market_module import (
    load_market_snapshot, print_market_table, unregister_market_module,
)
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.event.event_engine import ModuleEngine


def test_print_market_table_outputs_every_row_and_column(tmp_path, monkeypatch):
    """
    @brief 验证调试输出包含行情快照的全部行和列。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    market = pl.DataFrame({
        'datetime': [datetime(2026, 1, 1) + timedelta(days=i) for i in range(12)],
        'vt_symbol': ['SHSE.600000'] * 12,
        'close': [10.0 + i for i in range(12)],
        'note': ['含\t制表符\n和换行'] + ['普通值'] * 11,
    })
    monkeypatch.setattr(ParquetDataFeed, '_resolve_day_bar_dir', staticmethod(lambda root: root))
    monkeypatch.setattr(ParquetDataFeed, 'load_frame', lambda self, **kwargs: market)
    engine = ModuleEngine()
    config = ParquetConfig(root=str(tmp_path), start='2026-01-01', end='2026-01-12')
    try:
        load_market_snapshot(engine, config)
        output = tmp_path / 'debug' / 'market.tsv'
        assert print_market_table(engine, output_path=output) == 12
        with output.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.reader(stream, dialect='excel-tab'))
        assert rows[0] == market.columns
        assert len(rows) == 13
        assert rows[1][3] == '含\t制表符\n和换行'
        assert rows[-1][2] == '21.0'

        terminal = StringIO()
        monkeypatch.setattr(sys, 'stdout', terminal)
        assert print_global_market(engine, page_size=5) == 12
        display = terminal.getvalue()
        assert '全局行情表' in display
        assert 'rows=12' in display
        assert 'symbols=1' in display
        assert 'rows 11-12 / 12' in display
        assert r'含\t制表符\n和换行' in display
        assert '21.0' in display
        assert 'omitted' not in display
        assert display.count('SHSE.600000') == 12

        terminal.seek(0)
        terminal.truncate()
        assert print_market_table(engine, max_rows=2) == 2
        assert '10 rows omitted' in terminal.getvalue()
        assert terminal.getvalue().count('SHSE.600000') == 2
        # A preview limit never truncates the file export.
        assert print_market_table(engine, output_path=output, max_rows=2) == 12
        with output.open(encoding='utf-8', newline='') as stream:
            assert list(csv.reader(stream, dialect='excel-tab')) == rows
    finally:
        unregister_market_module(engine)


def test_print_market_table_requires_an_existing_snapshot():
    """
    @brief 验证未加载快照时无法打印行情表。
    """
    engine = ModuleEngine()
    with pytest.raises(RuntimeError, match='not registered'):
        print_global_market(engine)
    assert not engine.module_exists('market')
