"""Shared long-only ranking backtest for model predictions, independent of labels."""

from dataclasses import dataclass
import math

import numpy as np
import polars as pl

from vnpy.alpha.alpha_domain import FactorFrame, MarketFrame


@dataclass(frozen=True)
class RankingBacktestConfig:
    top_k: int = 30
    rebalance_every: int = 5
    entry_offset: int = 1
    initial_cash: float = 1_000_000
    buy_cost: float = 0.0005
    sell_cost: float = 0.0005
    slippage: float = 0.0005
    annual_days: int = 252

    def __post_init__(self):
        """
        @brief 校验排名回测的持仓数、调仓间隔以及成本参数。
        """
        for value in (
            self.top_k,
            self.rebalance_every,
            self.entry_offset,
            self.annual_days,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(
                    "backtest counts and entry_offset must be positive integers"
                )
        if (
            isinstance(self.initial_cash, bool)
            or not math.isfinite(self.initial_cash)
            or self.initial_cash <= 0
        ):
            raise ValueError("initial_cash must be finite and positive")
        for value in (self.buy_cost, self.sell_cost, self.slippage):
            if (
                isinstance(value, bool)
                or not math.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(
                    "costs and slippage must be finite fractions in [0, 1)"
                )


@dataclass(frozen=True)
class RankingBacktestResult:
    daily: pl.DataFrame
    trades: pl.DataFrame
    metrics: dict


def backtest_ranking(
    market: pl.DataFrame,
    predictions: pl.DataFrame,
    config: RankingBacktestConfig,
) -> RankingBacktestResult:
    """
    @brief Execute earlier scores at a later close, mark positions daily, deduct fees.

    Fractional shares and constant proportional costs are research assumptions.
    Optional can_buy/can_sell flags restrict execution. Missing held prices fail
    explicitly; they are never silently dropped from NAV or filled for trading.

    @param market (pl.DataFrame)
    @param predictions (pl.DataFrame)
    @param config (RankingBacktestConfig)
    """
    market = MarketFrame(market).frame
    signals = FactorFrame(predictions.select("datetime", "vt_symbol", "prediction"))
    signals.require_market_keys(MarketFrame(market))
    if (
        signals.frame.is_empty()
        or not signals.frame["prediction"].is_finite().fill_null(False).all()
    ):
        raise ValueError("backtest requires finite nonempty predictions")
    days = market["datetime"].unique().sort().to_list()
    snapshots = market.partition_by("datetime", as_dict=True)
    scores = signals.frame.partition_by("datetime", as_dict=True)
    first_signal = signals.frame["datetime"].min()
    first = days.index(first_signal)
    if first + config.entry_offset >= len(days):
        raise ValueError("no execution session after the first signal")
    positions = {}
    cash = previous_nav = float(config.initial_cash)
    daily, trades = [], []
    for index in range(first, len(days)):
        day = days[index]
        quotes = {
            row["vt_symbol"]: row for row in snapshots[(day,)].iter_rows(named=True)
        }

        def price(symbol, quotes=quotes, day=day):
            """
            @brief 读取当前交易日用于估值或成交的股票价格。

            @param symbol (str)
            @param quotes (dict[str, dict[str, Any]])
            @param day (date | datetime)
            """
            value = quotes.get(symbol, {}).get("close")
            if value is None or not math.isfinite(value) or value <= 0:
                raise ValueError(f"missing or invalid held price: {day} {symbol}")
            return float(value)

        def allowed(symbol, side, quotes=quotes):
            """
            @brief 检查行情是否允许指定方向的模拟交易。

            @param symbol (str)
            @param side (Literal["buy", "sell"])
            @param quotes (dict[str, dict[str, Any]])
            """
            row = quotes.get(symbol, {})
            value, volume = row.get("close"), row.get("volume", 1.0)
            return (
                value is not None
                and math.isfinite(value)
                and value > 0
                and volume is not None
                and math.isfinite(volume)
                and volume > 0
                and bool(row.get(f"can_{side}", True))
            )

        nav_before = cash + sum(
            quantity * price(symbol) for symbol, quantity in positions.items()
        )
        cost = notional = 0.0
        signal_index = index - config.entry_offset
        signal_day = days[signal_index] if signal_index >= first else None
        due = (
            signal_index >= first
            and (signal_index - first) % config.rebalance_every == 0
        )
        signal = scores.get((signal_day,)) if due else None
        if signal is not None:
            selected = (
                signal.sort(["prediction", "vt_symbol"], descending=[True, False])
                .head(config.top_k)["vt_symbol"]
                .to_list()
            )
            # Keep the signal-time selection; unavailable buys leave cash.
            targets = {
                symbol: nav_before / len(selected) / price(symbol)
                for symbol in selected
                if allowed(symbol, "buy")
            }
            for symbol in selected:
                if symbol in positions and not allowed(symbol, "buy"):
                    targets[symbol] = positions[symbol]

            def execute(symbol, quantity, side, day=day, signal_day=signal_day):
                """
                @brief 执行模拟买卖，并更新资金、持仓和成交记录。

                @param symbol (str)
                @param quantity (float)
                @param side (Literal["buy", "sell"])
                @param day (date | datetime)
                @param signal_day (date | datetime)
                """
                nonlocal cash, cost, notional
                close = price(symbol)
                fill = close * (
                    1 + config.slippage if side == "buy" else 1 - config.slippage
                )
                fee = (
                    quantity
                    * fill
                    * (config.buy_cost if side == "buy" else config.sell_cost)
                )
                signed = quantity if side == "buy" else -quantity
                cash -= signed * fill + fee
                positions[symbol] = positions.get(symbol, 0.0) + signed
                if positions[symbol] < 1e-10:
                    del positions[symbol]
                cost += abs(fill - close) * quantity + fee
                notional += close * quantity
                trades.append(
                    {
                        "datetime": day,
                        "signal_datetime": signal_day,
                        "vt_symbol": symbol,
                        "side": side,
                        "quantity": quantity,
                        "price": fill,
                        "commission": fee,
                    }
                )

            for symbol in sorted(list(positions)):
                quantity = positions[symbol] - targets.get(symbol, 0.0)
                if quantity > 1e-10 and allowed(symbol, "sell"):
                    execute(symbol, quantity, "sell")
            buys = {
                symbol: max(0.0, target - positions.get(symbol, 0.0))
                for symbol, target in targets.items()
                if allowed(symbol, "buy")
            }
            needed = sum(
                quantity * price(symbol) * (1 + config.slippage) * (1 + config.buy_cost)
                for symbol, quantity in buys.items()
            )
            scale = min(1.0, max(0.0, cash) / needed) if needed else 0.0
            for symbol, quantity in sorted(buys.items()):
                if quantity * scale > 1e-10:
                    execute(symbol, quantity * scale, "buy")
        nav = cash + sum(
            quantity * price(symbol) for symbol, quantity in positions.items()
        )
        daily.append(
            {
                "datetime": day,
                "nav": nav,
                "cash": cash,
                "holdings": len(positions),
                "return": nav / previous_nav - 1,
                "cost": cost,
                "turnover": notional / nav_before if nav_before else 0.0,
            }
        )
        previous_nav = nav
    frame = pl.DataFrame(daily)
    values = frame["nav"].to_numpy()
    returns = frame["return"].to_numpy()
    peaks = np.maximum.accumulate(np.r_[config.initial_cash, values])[1:]
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    metrics = {
        "total_return": float(values[-1] / config.initial_cash - 1),
        "max_drawdown": float(np.min(values / peaks - 1)),
        "sharpe": float(returns.mean() / std * np.sqrt(config.annual_days))
        if std
        else None,
        "total_cost": float(frame["cost"].sum()),
        "mean_turnover": float(frame["turnover"].mean()),
        "trade_count": len(trades),
        "sessions": len(daily),
    }
    trade_schema = {
        "datetime": market.schema["datetime"],
        "signal_datetime": market.schema["datetime"],
        "vt_symbol": pl.String,
        "side": pl.String,
        "quantity": pl.Float64,
        "price": pl.Float64,
        "commission": pl.Float64,
    }
    return RankingBacktestResult(
        frame, pl.DataFrame(trades, schema=trade_schema), metrics
    )
