"""Training-only formula evaluation on one fixed set of cross sections."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from datetime import date, datetime

import numpy as np
import polars as pl

from vnpy.alpha.alpha_domain import MarketFrame
from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_normalization import POOL_NORMALIZATION, normalize_cross_section
from vnpy.alpha.alpha_sample_diagnostics import with_history_counts
from vnpy.alpha.mining.mining_schema import tree_fingerprint


@dataclass(frozen=True)
class PoolMetrics:
    mean_ic: float
    mean_rank_ic: float
    ic_std: float
    squared_error: float
    days: int
    rows: int

    def as_dict(self) -> dict:
        return asdict(self)


class VnpyAlphaCalculator:
    """Evaluate every proposal on identical training rows and dates.

    Labels must include their actual exit_date. Future labels are removed before
    selecting the fixed sample. Warmup is shared by all candidates. A candidate
    with missing/nonfinite values or a constant daily cross section is rejected,
    rather than changing the sample to improve its apparent contribution.
    """

    def __init__(
        self, market: pl.DataFrame, labels: pl.DataFrame, *,
        train_end: date | datetime, warmup_bars: int = 1,
        min_assets: int = 10, min_days: int = 10, cache_size: int = 32,
    ) -> None:
        for name, value in (("warmup_bars", warmup_bars), ("min_assets", min_assets),
                            ("min_days", min_days), ("cache_size", cache_size)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if min_assets < 2:
            raise ValueError("min_assets must be at least two")
        required = {"datetime", "vt_symbol", "exit_date", "label"}
        if required - set(labels.columns):
            raise ValueError("labels require datetime, vt_symbol, exit_date and label")
        keys = labels.select("datetime", "vt_symbol")
        if any(keys.null_count().row(0)) or keys.is_duplicated().any():
            raise ValueError("label keys must be unique and non-null")
        self.market = MarketFrame(market).frame.filter(pl.col("datetime") < train_end)
        self.train_end = train_end
        self.warmup_bars = warmup_bars
        self.min_assets = min_assets
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        history = with_history_counts(self.market).select("datetime", "vt_symbol", "history_bars")
        sample = (
            labels.filter(
                (pl.col("datetime") < train_end)
                & (pl.col("exit_date") < train_end)
                & (pl.col("exit_date") > pl.col("datetime"))
                & pl.col("label").is_finite()
            )
            .join(history, on=["datetime", "vt_symbol"], how="inner")
            .filter(pl.col("history_bars") >= warmup_bars)
        )
        usable = sample.group_by("datetime").agg(
            pl.len().alias("assets"), pl.col("label").n_unique().alias("unique_labels"),
        ).filter((pl.col("assets") >= min_assets) & (pl.col("unique_labels") > 1))
        self.sample = sample.join(usable.select("datetime"), on="datetime", how="inner").sort(
            "datetime", "vt_symbol",
        )
        self.days = usable.height
        if self.days < min_days:
            raise ValueError("not enough fixed training cross sections after warmup and label purging")
        counts = self.sample.group_by("datetime", maintain_order=True).len()["len"].to_numpy()
        ends = np.cumsum(counts)
        self.sections = tuple(slice(int(end - count), int(end)) for count, end in zip(counts, ends, strict=True))
        self.target = self.normalize(self.sample["label"].to_numpy())

    def normalize(self, values: np.ndarray) -> np.ndarray:
        """Center each daily cross section and scale it to unit L2 norm."""
        values = np.asarray(values, dtype=float)
        if values.shape != (self.sample.height,) or not np.isfinite(values).all():
            raise ValueError("factor must be finite on every fixed training row")
        result = np.empty_like(values)
        for section in self.sections:
            result[section] = normalize_cross_section(values[section])
        result.setflags(write=False)
        return result

    def evaluate_alpha(self, alpha: Alpha) -> np.ndarray:
        key = tree_fingerprint(alpha.parse())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        # A reserved internal name keeps arbitrary Alpha names out of joins.
        engine = AlphaEngine([Alpha("pool_value", alpha.formula)])
        if engine.min_bars > self.warmup_bars:
            raise ValueError("factor lookback exceeds the fixed pool warmup")
        factors = engine.calculate(self.market).select("datetime", "vt_symbol", "pool_value")
        values = self.sample.select("datetime", "vt_symbol").join(
            factors, on=["datetime", "vt_symbol"], how="left", maintain_order="left",
        )["pool_value"].to_numpy()
        normalized = self.normalize(values)
        self._cache[key] = normalized
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return normalized

    def metrics(self, prediction: np.ndarray) -> PoolMetrics:
        prediction = np.asarray(prediction, dtype=float)
        if prediction.shape != self.target.shape or not np.isfinite(prediction).all():
            raise ValueError("prediction must be finite on the fixed training sample")
        ics, ranks = [], []
        for section in self.sections:
            z, y = prediction[section], self.target[section]
            z = z - z.mean()
            norm = float(np.linalg.norm(z))
            if norm <= 1e-12:
                # A zero prediction has no ranking information; keep the date.
                ics.append(0.0)
                ranks.append(0.0)
                continue
            ics.append(float(np.clip(z @ y / norm, -1, 1)))
            zr = pl.Series(z).rank("average").to_numpy()
            yr = pl.Series(y).rank("average").to_numpy()
            zr, yr = zr - zr.mean(), yr - yr.mean()
            denominator = float(np.linalg.norm(zr) * np.linalg.norm(yr))
            ranks.append(float(np.clip(zr @ yr / denominator, -1, 1)) if denominator else 0.0)
        error = prediction - self.target
        return PoolMetrics(
            float(np.mean(ics)), float(np.mean(ranks)),
            float(np.std(ics, ddof=1)) if self.days > 1 else 0.0,
            float(error @ error / self.days), self.days, self.sample.height,
        )

    def sample_metadata(self) -> dict:
        return {
            "train_end_exclusive": self.train_end.isoformat(),
            "signal_start": self.sample["datetime"].min().isoformat(),
            "signal_end": self.sample["datetime"].max().isoformat(),
            "last_label_exit": self.sample["exit_date"].max().isoformat(),
            "warmup_bars": self.warmup_bars, "min_assets": self.min_assets,
            "days": self.days, "rows": self.sample.height,
            "assets": self.sample["vt_symbol"].n_unique(),
            "sample_policy": "fixed label-eligible training rows; reject incomplete or constant factors",
            "normalization": POOL_NORMALIZATION,
        }
