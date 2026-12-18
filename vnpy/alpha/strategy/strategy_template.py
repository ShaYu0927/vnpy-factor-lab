from abc import ABCMeta, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING

import polars as pl

from vnpy.alpha.alpha_trading import BarData, Direction, Offset, OrderData, TradeData


if TYPE_CHECKING:
    from vnpy.alpha.strategy.strategy_backtesting import BacktestingEngine


class AlphaStrategy(metaclass=ABCMeta):
    """Alpha strategy template class"""

    def __init__(
        self,
        strategy_engine: "BacktestingEngine",
        strategy_name: str,
        vt_symbols: list[str],
        setting: dict
    ) -> None:
        """
        @brief Constructor

        @param strategy_engine (BacktestingEngine)
        @param strategy_name (str)
        @param vt_symbols (list[str])
        @param setting (dict)
        """
        self.strategy_engine: BacktestingEngine = strategy_engine
        self.strategy_name: str = strategy_name
        self.vt_symbols: list[str] = vt_symbols

        # Position data dictionaries
        self.pos_data: dict[str, float] = defaultdict(float)        # Actual positions
        self.target_data: dict[str, float] = defaultdict(float)     # Target positions

        # Order cache containers
        self.orders: dict[str, OrderData] = {}
        self.active_orderids: set[str] = set()

        # Set strategy parameters
        for k, v in setting.items():
            if hasattr(self, k):
                setattr(self, k, v)

    @abstractmethod
    def on_init(self) -> None:
        """
        @brief Initialization callback
        """
        pass

    @abstractmethod
    def on_bars(self, bars: dict[str, BarData]) -> None:
        """
        @brief Bar slice callback

        @param bars (dict[str, BarData])
        """
        pass

    @abstractmethod
    def on_trade(self, trade: TradeData) -> None:
        """
        @brief Trade callback

        @param trade (TradeData)
        """
        pass

    def update_trade(self, trade: TradeData) -> None:
        """
        @brief Update trade data

        @param trade (TradeData)
        """
        if trade.direction == Direction.LONG:
            self.pos_data[trade.vt_symbol] += trade.volume
        else:
            self.pos_data[trade.vt_symbol] -= trade.volume

        self.on_trade(trade)

    def update_order(self, order: OrderData) -> None:
        """
        @brief Update order data

        @param order (OrderData)
        """
        self.orders[order.vt_orderid] = order

        if not order.is_active() and order.vt_orderid in self.active_orderids:
            self.active_orderids.remove(order.vt_orderid)

    def get_signal(self) -> pl.DataFrame:
        """
        @brief Get current signal
        """
        return self.strategy_engine.get_signal()

    def buy(self, vt_symbol: str, price: float, volume: float) -> list[str]:
        """
        @brief Buy to open position

        @param vt_symbol (str)
        @param price (float)
        @param volume (float)
        """
        return self.send_order(vt_symbol, Direction.LONG, Offset.OPEN, price, volume)

    def sell(self, vt_symbol: str, price: float, volume: float) -> list[str]:
        """
        @brief Sell to close position

        @param vt_symbol (str)
        @param price (float)
        @param volume (float)
        """
        return self.send_order(vt_symbol, Direction.SHORT, Offset.CLOSE, price, volume)

    def short(self, vt_symbol: str, price: float, volume: float) -> list[str]:
        """
        @brief Sell to open position

        @param vt_symbol (str)
        @param price (float)
        @param volume (float)
        """
        return self.send_order(vt_symbol, Direction.SHORT, Offset.OPEN, price, volume)

    def cover(self, vt_symbol: str, price: float, volume: float) -> list[str]:
        """
        @brief Buy to close position

        @param vt_symbol (str)
        @param price (float)
        @param volume (float)
        """
        return self.send_order(vt_symbol, Direction.LONG, Offset.CLOSE, price, volume)

    def send_order(
        self,
        vt_symbol: str,
        direction: Direction,
        offset: Offset,
        price: float,
        volume: float
    ) -> list[str]:
        """
        @brief Send order

        @param vt_symbol (str)
        @param direction (Direction)
        @param offset (Offset)
        @param price (float)
        @param volume (float)
        """
        vt_orderids: list = self.strategy_engine.send_order(
            self, vt_symbol, direction, offset, price, volume
        )

        for vt_orderid in vt_orderids:
            self.active_orderids.add(vt_orderid)

        return vt_orderids

    def cancel_order(self, vt_orderid: str) -> None:
        """
        @brief Cancel order

        @param vt_orderid (str)
        """
        self.strategy_engine.cancel_order(self, vt_orderid)

    def cancel_all(self) -> None:
        """
        @brief Cancel all active orders
        """
        for vt_orderid in list(self.active_orderids):
            self.cancel_order(vt_orderid)

    def get_pos(self, vt_symbol: str) -> float:
        """
        @brief Query current position

        @param vt_symbol (str)
        """
        return self.pos_data[vt_symbol]

    def get_target(self, vt_symbol: str) -> float:
        """
        @brief Query target position

        @param vt_symbol (str)
        """
        return self.target_data[vt_symbol]

    def set_target(self, vt_symbol: str, target: float) -> None:
        """
        @brief Set target position

        @param vt_symbol (str)
        @param target (float)
        """
        self.target_data[vt_symbol] = target

    def execute_trading(self, bars: dict[str, BarData], price_add: float) -> None:
        """
        @brief Execute position adjustment based on targets

        @param bars (dict[str, BarData])
        @param price_add (float)
        """
        self.cancel_all()

        # Only send orders for contracts with current bar data
        for vt_symbol, bar in bars.items():
            # Calculate position difference
            target: float = self.get_target(vt_symbol)
            pos: float = self.get_pos(vt_symbol)
            diff: float = target - pos

            # Long position
            if diff > 0:
                # Calculate long order price
                order_price: float = bar.close_price * (1 + price_add)

                # Calculate cover and buy volumes
                cover_volume: float = 0
                buy_volume: float = 0

                if pos < 0:
                    cover_volume = min(diff, abs(pos))
                    buy_volume = diff - cover_volume
                else:
                    buy_volume = diff

                # Send corresponding orders
                if cover_volume:
                    self.cover(vt_symbol, order_price, cover_volume)

                if buy_volume:
                    self.buy(vt_symbol, order_price, buy_volume)
            # Short position
            elif diff < 0:
                # Calculate short order price
                order_price = bar.close_price * (1 - price_add)

                # Calculate sell and short volumes
                sell_volume: float = 0
                short_volume: float = 0

                if pos > 0:
                    sell_volume = min(abs(diff), pos)
                    short_volume = abs(diff) - sell_volume
                else:
                    short_volume = abs(diff)

                # Send corresponding orders
                if sell_volume:
                    self.sell(vt_symbol, order_price, sell_volume)

                if short_volume:
                    self.short(vt_symbol, order_price, short_volume)

    def write_log(self, msg: str) -> None:
        """
        @brief Write log message

        @param msg (str)
        """
        self.strategy_engine.write_log(msg, self)

    def get_cash_available(self) -> float:
        """
        @brief Get available cash
        """
        return self.strategy_engine.get_cash_available()

    def get_holding_value(self) -> float:
        """
        @brief Get holding market value
        """
        return self.strategy_engine.get_holding_value()

    def get_portfolio_value(self) -> float:
        """
        @brief Get total portfolio value
        """
        return self.get_cash_available() + self.get_holding_value()

    def get_cash(self) -> float:
        """
        @brief Legacy compatibility method
        """
        return self.get_cash_available()
