from __future__ import annotations

import math

from .math_base import MathBase
from .math_stat import StatMath


class ReturnMath(MathBase):
    """
    收益率、动量、波动率相关公式
    """

    @staticmethod
    def pct_change(current: float | int | None, previous: float | int | None, default: float = 0.0,) -> float:
        """
        @brief 普通收益率

        ret = current / previous - 1

        @param current (float | int | None)
        @param previous (float | int | None)
        @param default (float)
        """
        if not ReturnMath.is_valid(current) or not ReturnMath.is_valid(previous):
            return default

        previous = float(previous)

        if abs(previous) < ReturnMath.EPSILON:
            return default

        return float(current) / previous - 1.0

    @staticmethod
    def log_return(current: float | int | None, previous: float | int | None, default: float = 0.0,) -> float:
        """
        @brief 对数收益率

        ret = ln(current / previous)

        @param current (float | int | None)
        @param previous (float | int | None)
        @param default (float)
        """
        if not ReturnMath.is_valid(current) or not ReturnMath.is_valid(previous):
            return default

        current = float(current)
        previous = float(previous)

        if current <= 0 or previous <= 0:
            return default

        return math.log(current / previous)

    @staticmethod
    def pct_returns(values: list[float | int | None]) -> list[float]:
        """
        @brief 普通收益率序列

        @param values (list[float | int | None])
        """
        clean_values = ReturnMath.clean(values)

        if len(clean_values) < 2:
            return []

        returns: list[float] = []

        for i in range(1, len(clean_values)):
            returns.append(
                ReturnMath.pct_change(clean_values[i], clean_values[i - 1])
            )

        return returns

    @staticmethod
    def log_returns(values: list[float | int | None]) -> list[float]:
        """
        @brief 对数收益率序列

        @param values (list[float | int | None])
        """
        clean_values = ReturnMath.clean(values)

        if len(clean_values) < 2:
            return []

        returns: list[float] = []

        for i in range(1, len(clean_values)):
            returns.append(
                ReturnMath.log_return(clean_values[i], clean_values[i - 1])
            )

        return returns

    @staticmethod
    def momentum(values: list[float | int | None], window: int, default: float = 0.0,) -> float:
        """
        @brief 动量

        momentum = latest / previous - 1

        @param values (list[float | int | None])
        @param window (int)
        @param default (float)
        """
        clean_values = ReturnMath.clean(values)

        if len(clean_values) <= window:
            return default

        latest = clean_values[-1]
        previous = clean_values[-window - 1]

        return ReturnMath.pct_change(latest, previous, default=default)

    @staticmethod
    def volatility(values: list[float | int | None], window: int, use_log_return: bool = False, default: float = 0.0,) -> float:
        """
        @brief 波动率

        默认使用普通收益率标准差。

        @param values (list[float | int | None])
        @param window (int)
        @param use_log_return (bool)
        @param default (float)
        """
        tail_values = ReturnMath.tail(values, window + 1)

        if len(tail_values) < window + 1:
            return default

        if use_log_return:
            returns = ReturnMath.log_returns(tail_values)
        else:
            returns = ReturnMath.pct_returns(tail_values)

        return StatMath.std(returns, default=default)