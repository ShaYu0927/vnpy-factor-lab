"""Causal multi-factor windows for the shared training and inference pipeline."""

from collections.abc import Sequence

import polars as pl

from vnpy.alpha.alpha_domain import FactorFrame, MarketFrame


def factor_windows(
    factors: pl.DataFrame, market: pl.DataFrame, feature_names: Sequence[str], window_size: int = 20,
) -> pl.DataFrame:
    """
    @brief One row per signal, oldest session first. No labels or future prices required.

    @param factors (pl.DataFrame)
    @param market (pl.DataFrame)
    @param feature_names (Sequence[str])
    @param window_size (int)
    """
    if type(window_size) is not int or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    names = tuple(feature_names)
    keys = ("datetime", "vt_symbol")
    if not names or len(set(names)) != len(names) or set(names).intersection((*keys, "label", "_session")):
        raise ValueError("expected unique factor names excluding keys and labels")
    source = FactorFrame(factors.select(*keys, *names))
    source.require_market_keys(MarketFrame(market))
    calendar = market.select("datetime").unique().sort("datetime").with_row_index("_session")
    rows = source.frame.join(calendar, on="datetime").sort("vt_symbol", "datetime")
    # One observation per key. Matching endpoints imply every intermediate session exists.
    first = pl.col("_session").shift(window_size - 1).over("vt_symbol")
    complete = first + (window_size - 1) == pl.col("_session")
    lags = [
        pl.col(name).shift(lag).over("vt_symbol").cast(pl.Float32).alias(f"lag{lag}_{name}")
        for lag in reversed(range(window_size)) for name in names
    ]
    windows = rows.select(*keys, complete.alias("_complete"), *lags)
    return (
        windows.filter(pl.col("_complete") & pl.all_horizontal(pl.exclude(*keys, "_complete").is_finite()))
        .drop("_complete").sort(*keys)
    )
