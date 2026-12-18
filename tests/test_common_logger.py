"""Verify readable output, complete tables and asynchronous logger shutdown."""

from datetime import datetime
from io import StringIO
import logging
import sys

import polars as pl
import pytest

from vnpy.common.common_logger import (
    ConsoleFormatter, get_logger, init_global_logger, log_table,
    print_table, shutdown_global_logger,
)


def test_console_format_aligns_multiline_and_retains_exception_details():
    """
    @brief 验证多行日志对齐并保留异常详情。
    """
    record = logging.LogRecord('quant.market', logging.WARNING, __file__, 1,
                               'first %s\nsecond', ('line',), None)
    text = ConsoleFormatter().format(record)
    first, second = text.splitlines()
    assert 'WARNING  | market' in first
    assert first.endswith('first line')
    assert second.index('second') == first.index('first line')
    assert '\x1b' not in text
    try:
        raise ValueError('test failure')
    except ValueError:
        record.exc_info = sys.exc_info()
    assert 'ValueError: test failure' in ConsoleFormatter().format(record)
    assert '\x1b[33m' in ConsoleFormatter(color=True).format(record)


def test_shutdown_drains_queue_closes_files_and_restart_does_not_duplicate(tmp_path, monkeypatch):
    """
    @brief 验证关闭日志时清空待写队列，且重启后日志不会重复。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    shutdown_global_logger()
    terminal = StringIO()
    monkeypatch.setattr(sys, 'stdout', terminal)
    for run in range(2):
        init_global_logger(log_dir=str(tmp_path))
        logger = get_logger('market')
        for row in range(30):
            logger.info('run=%d row=%d 中文', run, row)
        get_logger('quantized').info('namespace boundary')
        shutdown_global_logger()
    log = next(tmp_path.glob('quant_*.log')).read_text(encoding='utf-8')
    for run in range(2):
        assert terminal.getvalue().count(f'run={run} row=29 中文') == 1
        assert log.count(f'run={run} row=29 中文') == 1
    assert '\x1b' not in log + terminal.getvalue()
    assert 'quant.quantized' in log
    assert 'MainThread' in log
    assert not logging.getLogger('quant').handlers
    # Windows cannot rename a log file left open by the listener.
    path = next(tmp_path.glob('quant_*.log'))
    path.rename(path.with_suffix('.closed'))


def test_full_table_ignores_polars_display_limits_and_escapes_control_characters():
    """
    @brief 验证表格完整输出，并转义控制字符。
    """
    frame = pl.DataFrame({
        '日期': [datetime(2026, 1, 1)] * 205,
        '股票': ['沪市'] * 205,
        '序号': list(range(205)),
        '备注': ['第一行\t换行\n\x1b[31m'] + [None] * 203 + ['最后一行'],
    })
    stream = StringIO()
    with pl.Config(tbl_rows=1, tbl_cols=1):
        assert print_table(frame, page_size=100, stream=stream) == 205
    text = stream.getvalue()
    assert 'rows 201-205 / 205' in text
    assert text.count('沪市') == 205
    assert r'第一行\t换行\n\x1b[31m' in text
    assert '\x1b' not in text
    assert '最后一行' in text
    assert 'omitted' not in text
    assert '日期' in text and '备注' in text


def test_shutdown_tolerates_a_console_closed_by_the_host(monkeypatch):
    """
    @brief 验证宿主已关闭控制台时日志仍能正常清理。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    shutdown_global_logger()
    terminal = StringIO()
    monkeypatch.setattr(sys, 'stdout', terminal)
    init_global_logger(enable_file=False)
    terminal.close()
    shutdown_global_logger()
    shutdown_global_logger()


def test_empty_preview_limits_and_log_table_route_to_selected_logger():
    """
    @brief 验证空表预览范围和表格日志写入所选的记录器。
    """
    stream = StringIO()
    assert print_table(pl.DataFrame({'close': []}), stream=stream) == 0
    assert 'no rows' in stream.getvalue()
    frame = pl.DataFrame({'close': [1, 2, 3]})
    logger = logging.Logger('preview')
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    log_table(frame, title='行情', logger=logger, max_rows=1)
    assert '行情' in stream.getvalue()
    assert '2 rows omitted' in stream.getvalue()


@pytest.mark.parametrize('options', [
    {'max_rows': -1}, {'max_rows': True}, {'max_rows': 1.5},
    {'page_size': 0}, {'page_size': False}, {'page_size': '5'},
])
def test_invalid_table_options_fail_before_writing(options):
    """
    @brief 验证无效表格选项在开始写入前报告错误。

    @param options (dict)
    """
    stream = StringIO()
    with pytest.raises(ValueError):
        print_table(pl.DataFrame({'close': [1]}), stream=stream, **options)
    assert not stream.getvalue()
