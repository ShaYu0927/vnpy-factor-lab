from datetime import datetime
from enum import Enum
from typing import Union

import polars as pl


class DataProxy:
    """Feature data proxy"""

    def __init__(self, df: pl.DataFrame) -> None:
        """
        @brief Constructor

        @param df (pl.DataFrame)
        """
        self.name: str = df.columns[-1]
        self.df: pl.DataFrame = df.rename({self.name: "data"})

        # Note that for numerical expressions, variables should be placed before numbers. e.g. a * 2

    def result(self, s: pl.Series) -> "DataProxy":
        """
        @brief Convert series data to feature object

        @param s (pl.Series)
        """
        result: pl.DataFrame = self.df[["datetime", "vt_symbol"]]
        result = result.with_columns(other=s)

        return DataProxy(result)

    def __add__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Addition operation

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] + other.df["data"]
        else:
            s = self.df["data"] + other
        return self.result(s)

    def __radd__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Right addition operation.

        @param other (Union['DataProxy', int, float])
        """
        return self + other

    def __sub__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Subtraction operation

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] - other.df["data"]
        else:
            s = self.df["data"] - other
        return self.result(s)

    def __rsub__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Right subtraction operation.

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = other.df["data"] - self.df["data"]
        else:
            s = other - self.df["data"]
        return self.result(s)

    def __mul__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Multiplication operation

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] * other.df["data"]
        else:
            s = self.df["data"] * other
        return self.result(s)

    def __rmul__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Right multiplication operation

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] * other.df["data"]
        else:
            s = self.df["data"] * other
        return self.result(s)

    def __truediv__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Division operation

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] / other.df["data"]
        else:
            s = self.df["data"] / other
        return self.result(s)

    def __rtruediv__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Right division operation.

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = other.df["data"] / self.df["data"]
        else:
            s = other / self.df["data"]
        return self.result(s)

    def __abs__(self) -> "DataProxy":
        """
        @brief Get absolute value
        """
        s: pl.Series = self.df["data"].abs()
        return self.result(s)

    def __gt__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Greater than comparison

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] > other.df["data"]
        else:
            s = self.df["data"] > other
        return self.result(s.cast(pl.Int32))

    def __ge__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Greater than or equal comparison

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] >= other.df["data"]
        else:
            s = self.df["data"] >= other
        return self.result(s.cast(pl.Int32))

    def __lt__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Less than comparison

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] < other.df["data"]
        else:
            s = self.df["data"] < other
        return self.result(s.cast(pl.Int32))

    def __le__(self, other: Union["DataProxy", int, float]) -> "DataProxy":
        """
        @brief Less than or equal comparison

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s: pl.Series = self.df["data"] <= other.df["data"]
        else:
            s = self.df["data"] <= other
        return self.result(s.cast(pl.Int32))

    def __eq__(self, other: Union["DataProxy", int, float]) -> "DataProxy":    # type: ignore
        """
        @brief Equal comparison

        @param other (Union['DataProxy', int, float])
        """
        if isinstance(other, DataProxy):
            s = self.df["data"] == other.df["data"]
        else:
            s = self.df["data"] == other
        return self.result(s.cast(pl.Int32))


def calculate_by_expression(df: pl.DataFrame, expression: str) -> pl.DataFrame:
    """
    @brief Execute calculation based on expression

    @param df (pl.DataFrame)
    @param expression (str)
    """
    # Import operators locally to avoid polluting global namespace
    from .dataset_ts_function import (              # noqa
        ts_delay,
        ts_min, ts_max,
        ts_argmax, ts_argmin,
        ts_rank, ts_sum,
        ts_mean, ts_std,
        ts_slope, ts_quantile,
        ts_rsquare, ts_resi,
        ts_corr,
        ts_less, ts_greater,
        ts_log, ts_abs,
        ts_delta, ts_cov,
        ts_decay_linear,
        ts_product
    )
    from .dataset_cs_function import (              # noqa
        cs_rank,
        cs_mean,
        cs_std,
        cs_sum,
        cs_scale
    )
    try:
        from .dataset_ta_function import (          # noqa
            ta_rsi,
            ta_atr
        )
    except ModuleNotFoundError as exc:
        # TA-Lib is optional for expressions that do not use TA operators.
        if exc.name != "talib":
            raise
    from .dataset_math_function import (              # noqa
        less, greater, log, abs,
        sign, pow1, pow2,
        quesval, quesval2
    )

    # Extract feature objects to local space
    d: dict = locals()

    for column in df.columns:
        # Filter index columns
        if column in {"datetime", "vt_symbol"}:
            continue

        # Cache feature df
        column_df = df[["datetime", "vt_symbol", column]]
        d[column] = DataProxy(column_df)

    # Use eval to execute calculation
    other: DataProxy = eval(expression, {}, d)

    # Return result DataFrame
    return other.df


def calculate_by_polars(df: pl.DataFrame, expression: pl.expr.expr.Expr) -> pl.DataFrame:
    """
    @brief Execute calculation based on Polars expression

    @param df (pl.DataFrame)
    @param expression (pl.expr.expr.Expr)
    """
    return df.select([
        "datetime",
        "vt_symbol",
        expression.alias("data")
    ])


def to_datetime(arg: datetime | str) -> datetime:
    """
    @brief Convert time data type

    @param arg (datetime | str)
    """
    if isinstance(arg, str):
        if "-" in arg:
            fmt: str = "%Y-%m-%d"
        else:
            fmt = "%Y%m%d"

        return datetime.strptime(arg, fmt)
    else:
        return arg


class Segment(Enum):
    """Data segment enumeration values"""

    TRAIN = 1
    VALID = 2
    TEST = 3
