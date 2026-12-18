"""Compare factor rankings using training-period cross sections only."""

import polars as pl

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha


class TrainingDiversity:
    def __init__(self, market: pl.DataFrame, *, min_assets: int, min_days: int):
        """
        @brief 准备训练期因子排名的多样性比较缓存。

        @param market (pl.DataFrame)
        @param min_assets (int)
        @param min_days (int)
        """
        self.market = market
        self.min_assets = min_assets
        self.min_days = min_days
        self.selected: list[tuple[str, pl.DataFrame]] = []

    def calculate(self, alpha: Alpha) -> pl.DataFrame:
        """
        @brief 计算候选因子在训练截面上的排名。

        @param alpha (Alpha)
        """
        result = AlphaEngine([Alpha("diversity_value", alpha.formula)]).calculate(self.market)
        return result.select("datetime", "vt_symbol", "diversity_value").filter(
            pl.col("diversity_value").is_finite()
        )

    def compare(self, values: pl.DataFrame) -> tuple[float | None, str | None, int]:
        """
        @brief 比较候选与已有因子的排名相关性。

        @param values (pl.DataFrame)
        """
        largest, closest, closest_days = 0.0, None, 0
        for name, existing in self.selected:
            paired = values.join(existing, on=["datetime", "vt_symbol"], suffix="_other")
            daily = (paired.with_columns(
                pl.col("diversity_value").rank("average").over("datetime").alias("a"),
                pl.col("diversity_value_other").rank("average").over("datetime").alias("b"),
            ).group_by("datetime").agg(
                pl.len().alias("assets"), pl.corr("a", "b").alias("corr"),
            ).filter((pl.col("assets") >= self.min_assets) & pl.col("corr").is_finite()))
            if daily.height < self.min_days:
                return None, name, daily.height
            correlation = abs(float(daily["corr"].mean()))
            if closest is None or correlation > largest:
                largest, closest, closest_days = correlation, name, daily.height
        return largest, closest, closest_days

    def add(self, name: str, values: pl.DataFrame) -> None:
        """
        @brief 缓存已经接纳的因子排名供后续去重。

        @param name (str)
        @param values (pl.DataFrame)
        """
        self.selected.append((name, values))
