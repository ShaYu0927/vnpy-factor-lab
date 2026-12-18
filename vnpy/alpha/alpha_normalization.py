"""Cross-sectional normalization shared by research and factor inference."""

from __future__ import annotations

import numpy as np


POOL_NORMALIZATION = "daily cross-section centered unit L2 norm on fixed training sample"


def normalize_cross_section(values: np.ndarray) -> np.ndarray:
    """
    @brief Center one complete cross section and scale to unit L2 norm.

    @param values (np.ndarray)
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("cross section must contain at least two finite values")
    scale = float(np.max(np.abs(values)))
    centered = values / scale if scale else values.copy()
    centered = centered - centered.mean()
    norm = float(np.linalg.norm(centered))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("constant or numerically degenerate cross section")
    result = centered / norm
    result.setflags(write=False)
    return result
