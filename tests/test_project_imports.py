"""Verify local imports and the migrated alpha backtesting dependencies."""

import ast
import os
from datetime import datetime
from importlib.util import resolve_name
from pathlib import Path

import polars as pl
import pytest

from vnpy.alpha import AlphaLab, AlphaStrategy, BacktestingEngine
from vnpy.alpha.alpha_trading import BarData, Direction, Exchange, Interval, Status


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_project_imports_resolve_to_existing_modules() -> None:
    """
    @brief 验证项目内部导入均能定位已有模块。
    """
    invalid = []
    for source_root in (PROJECT_ROOT / "vnpy", PROJECT_ROOT / "tests"):
        for directory, folders, filenames in os.walk(source_root):
            folders[:] = [
                name for name in folders
                if not name.startswith(".")
                and name not in {"__pycache__", "venv", "env", "logs", "data"}
            ]
            for filename in filenames:
                if not filename.endswith(".py"):
                    continue
                path = Path(directory) / filename
                relative = path.relative_to(PROJECT_ROOT)
                package = ".".join(relative.parent.parts)
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                    if isinstance(node, ast.Import):
                        modules = [alias.name for alias in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        module = "." * node.level + (node.module or "")
                        modules = [resolve_name(module, package)]
                    else:
                        continue
                    for module in modules:
                        if module != "vnpy" and not module.startswith("vnpy."):
                            continue
                        target = PROJECT_ROOT.joinpath(*module.split("."))
                        if not (
                            target.with_suffix(".py").is_file()
                            or (target / "__init__.py").is_file()
                        ):
                            invalid.append(f"{relative}:{node.lineno}: {module}")
    assert not invalid, "Missing local import targets:\n" + "\n".join(invalid)


def test_alpha_lab_and_backtesting_use_migrated_trading_records(tmp_path: Path) -> None:
    """
    @brief 验证 Alpha 实验室和回测引擎使用迁移后的交易记录类型。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    class Strategy(AlphaStrategy):
        def on_init(self) -> None:
            """
            @brief 提供测试策略的初始化回调。
            """
            pass

        def on_bars(self, bars: dict[str, BarData]) -> None:
            """
            @brief 提供测试策略的行情回调。

            @param bars (dict[str, BarData])
            """
            pass

        def on_trade(self, trade) -> None:
            """
            @brief 提供测试策略的成交回调。

            @param trade (TradeData)
            """
            pass

    lab = AlphaLab(str(tmp_path))
    timestamp = datetime(2026, 1, 5)
    bar = BarData(
        gateway_name="TEST", symbol="600000", exchange=Exchange.SSE,
        datetime=timestamp, interval=Interval.DAILY,
        open_price=10, high_price=11, low_price=9, close_price=10, volume=100,
    )
    lab.save_bar_data([bar])
    restored = lab.load_bar_data(bar.vt_symbol, "d", timestamp, timestamp)
    assert len(restored) == 1
    assert restored[0].vt_symbol == bar.vt_symbol
    assert restored[0].close_price == bar.close_price

    lab.add_contract_setting(bar.vt_symbol, 0, 0, 1, 0.01)
    engine = BacktestingEngine(lab)
    engine.set_parameters([bar.vt_symbol], Interval.DAILY, timestamp, timestamp)
    engine.add_strategy(Strategy, {}, pl.DataFrame())
    engine.datetime = timestamp
    orderid = engine.strategy.buy(bar.vt_symbol, 10.004, 2)[0]
    order = engine.limit_orders[orderid]
    assert order.is_active()
    assert order.create_cancel_request().vt_symbol == bar.vt_symbol
    assert order.price == 10

    engine.bars[bar.vt_symbol] = bar
    engine.pre_closes[bar.vt_symbol] = 10
    engine.cross_order()
    assert order.status == Status.ALLTRADED
    assert not order.is_active()
    trade = engine.get_all_trades()[0]
    assert trade.direction == Direction.LONG
    assert trade.vt_orderid == orderid
    assert engine.strategy.get_pos(bar.vt_symbol) == 2
    assert engine.cash == pytest.approx(999_980)

    cancelled_id = engine.strategy.sell(bar.vt_symbol, 11, 1)[0]
    engine.strategy.cancel_order(cancelled_id)
    assert engine.limit_orders[cancelled_id].status == Status.CANCELLED
    assert cancelled_id not in engine.strategy.active_orderids
