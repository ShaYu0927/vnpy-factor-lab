"""Deterministic input tables shared by model tests."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl


def model_frames() -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    @brief Deterministic synthetic smoke data; never evidence of market performance.
    """
    rows, features = [], []
    rng = np.random.default_rng(42)
    prices = np.full(12, 20.0)
    for index in range(120):
        day = datetime(2025, 1, 1) + timedelta(days=index)
        for asset in range(12):
            prices[asset] *= np.exp(rng.normal(0, 0.01))
            rows.append(
                {
                    "datetime": day,
                    "vt_symbol": f"SHSE.{600000 + asset}",
                    "close": float(prices[asset]),
                    "volume": 100_000.0,
                }
            )
            features.append(
                {
                    "datetime": day,
                    "vt_symbol": f"SHSE.{600000 + asset}",
                    "factor_1": float(rng.normal()),
                    "factor_2": float(rng.normal()),
                }
            )
    return pl.DataFrame(features), pl.DataFrame(rows)
