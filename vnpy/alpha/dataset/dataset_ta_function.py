"""
Technical Analysis Operators
"""

import talib
import polars as pl
import pandas as pd

from .dataset_utility import DataProxy


def to_pd_series(feature: DataProxy) -> pd.Series:
    """
    @brief Convert to pandas.Series data structure

    @param feature (DataProxy)
    """
    series: pd.Series = feature.df.to_pandas().set_index(["datetime", "vt_symbol"])["data"]
    return series


def to_pl_dataframe(series: pd.Series) -> pl.DataFrame:
    """
    @brief Convert to polars.DataFrame data structure

    @param series (pd.Series)
    """
    return pl.from_pandas(series.reset_index().rename(columns={0: "data"}))


def ta_rsi(close: DataProxy, window: int) -> DataProxy:
    """
    @brief Calculate RSI indicator by contract

    @param close (DataProxy)
    @param window (int)
    """
    close_: pd.Series = to_pd_series(close)

    result: pd.Series = talib.RSI(close_, timeperiod=window)   # type: ignore

    df: pl.DataFrame = to_pl_dataframe(result)
    return DataProxy(df)


def ta_atr(high: DataProxy, low: DataProxy, close: DataProxy, window: int) -> DataProxy:
    """
    @brief Calculate ATR indicator by contract

    @param high (DataProxy)
    @param low (DataProxy)
    @param close (DataProxy)
    @param window (int)
    """
    high_: pd.Series = to_pd_series(high)
    low_: pd.Series = to_pd_series(low)
    close_: pd.Series = to_pd_series(close)

    result: pd.Series = talib.ATR(high_, low_, close_, timeperiod=window)   # type: ignore

    df: pl.DataFrame = to_pl_dataframe(result)
    return DataProxy(df)
