"""Single-symbol daily windows in chronological order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view

from vnpy.alpha.alpha_domain import MarketFrame


OHLCVA = ("open", "high", "low", "close", "volume", "amount")


@dataclass(frozen=True, slots=True)
class WindowSpec:
    lookback: int = 60
    horizon: int = 1
    fields: tuple[str, ...] = OHLCVA

    def __post_init__(self) -> None:
        for n in (self.lookback, self.horizon):
            if type(n) is not int or n < 1:
                raise ValueError("lookback and horizon must be positive integers")
        if isinstance(self.fields, str) or not self.fields:
            raise ValueError("fields must be a nonempty sequence of names")
        object.__setattr__(self, "fields", tuple(self.fields))
        if any(not isinstance(f, str) or not f.strip() or f in {"datetime", "vt_symbol", "as_of"}
               for f in self.fields) or len(set(self.fields)) != len(self.fields):
            raise ValueError("fields must be unique, nonempty data columns")


@dataclass(frozen=True, slots=True)
class ForecastInput:
    """Only the calendar of the forecast horizon is known at prediction time."""

    history: np.ndarray       # [batch, lookback, fields]
    history_dates: np.ndarray
    target_dates: np.ndarray


@dataclass(frozen=True, slots=True)
class SequenceBatch:
    inputs: ForecastInput
    targets: np.ndarray       # [batch, horizon, fields]


class TimeSeriesDataset:
    """One bar per observed trading day. Never fill absent bars or mix symbols."""

    def __init__(self, market: pl.DataFrame, spec: WindowSpec = WindowSpec()) -> None:
        frame = MarketFrame(market).frame
        if frame.is_empty() or frame["vt_symbol"].n_unique() != 1:
            raise ValueError("time series requires exactly one symbol")
        if frame["datetime"].dt.date().n_unique() != frame.height:
            raise ValueError("expected one daily bar per date")
        for name in spec.fields:
            if name not in frame.columns or not frame.schema[name].is_numeric():
                raise ValueError(f"missing or non-numeric time series field: {name}")
        self.symbol = frame["vt_symbol"][0]
        self.spec = spec
        self.dates = np.array(frame["datetime"].to_list(), dtype=object)
        self.values = frame.select(spec.fields).to_numpy().astype(np.float64)
        if not np.isfinite(self.values).all():
            raise ValueError("time series values must be finite")
        if len(self.dates) < spec.lookback:
            raise ValueError("insufficient history for lookback")

    def windows(self, start: int, stop: int) -> SequenceBatch:
        """Keep targets entirely in [start, stop). History may precede start."""
        length, horizon = self.spec.lookback, self.spec.horizon
        first = max(start, length)
        if not 0 <= start < stop <= len(self.dates) or first + horizon > stop:
            raise ValueError("insufficient history or targets for this segment")
        # Slice before windowing so the learner never receives a view of later segments.
        index = slice(first - length, stop)
        width = length + horizon
        values = sliding_window_view(self.values[index], width, axis=0).swapaxes(1, 2)
        dates = sliding_window_view(self.dates[index], width)
        inputs = ForecastInput(values[:, :length].copy(), dates[:, :length].copy(),
                               dates[:, length:].copy())
        return SequenceBatch(inputs, values[:, length:].copy())

    def latest(self, target_dates: Sequence[date | datetime]) -> ForecastInput:
        """Use the supplied trading calendar, including weekends and holiday gaps."""
        if len(target_dates) != self.spec.horizon:
            raise ValueError("target_dates must match horizon")
        previous = self.dates[-1]
        for current in target_dates:
            if type(current) is not type(previous) or (
                isinstance(current, datetime) and current.tzinfo != previous.tzinfo
            ):
                raise ValueError("target_dates must match historical date type and timezone")
            if current <= previous or (isinstance(current, datetime) and current.date() == previous.date()):
                raise ValueError("target_dates must be strictly increasing future days")
            previous = current
        n = self.spec.lookback
        return ForecastInput(self.values[None, -n:].copy(), self.dates[None, -n:].copy(),
                             np.array([target_dates], dtype=object))
