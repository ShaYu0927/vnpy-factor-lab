"""Immutable factor-pool snapshots consumed by the factor module."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import polars as pl

from .alpha_definition import AlphaDefinition
from .alpha_engine import AlphaEngine, AlphaSample
from .alpha_formula import Alpha
from .alpha_sample_diagnostics import with_history_counts
from .alpha_normalization import POOL_NORMALIZATION, normalize_cross_section


@dataclass(frozen=True)
class FrozenAlphaPool:
    """
    A daily combination with fixed formula order and signed weights.

    Legacy research snapshots marked inference_ready=false are supported when
    they declare the normalization and warmup contract. Loading never fits or
    mutates the source pool.
    """

    alphas: tuple[Alpha, ...]
    weights: tuple[float, ...]
    train_end: date
    warmup_bars: int
    min_assets: int
    version: int
    snapshot: bytes

    @classmethod
    def load(cls, path: str | Path) -> FrozenAlphaPool:
        """
        @brief 从磁盘读取并校验冻结因子池。

        @param path (str | Path)
        """
        return cls.from_bytes(Path(path).expanduser().read_bytes())

    @classmethod
    def from_bytes(cls, raw: bytes) -> FrozenAlphaPool:
        """
        @brief 解析因子池快照字节并构建冻结对象。

        @param raw (bytes)
        """
        payload = json.loads(raw)
        if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
            raise ValueError("factor pool requires schema_version=1")
        if payload.get("mode") != "ga_candidate_pool_selection":
            raise ValueError("expected a ga_candidate_pool_selection artifact")
        sample = payload.get("sample")
        if not isinstance(sample, dict) or sample.get("normalization") != POOL_NORMALIZATION:
            raise ValueError("unsupported factor pool normalization")
        try:
            boundary = datetime.fromisoformat(sample["train_end_exclusive"])
            if boundary.time() != time.min:
                raise ValueError("daily training boundary must be midnight")
            train_end = boundary.date()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("factor pool requires a daily train_end_exclusive boundary") from exc
        warmup = sample.get("warmup_bars")
        minimum = sample.get("min_assets", 2)
        version = payload.get("version", 0)
        for name, value, lower in (("warmup_bars", warmup, 1), ("min_assets", minimum, 2), ("version", version, 0)):
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError(f"factor pool {name} must be an integer >= {lower}")
        records = payload.get("alphas")
        if not isinstance(records, list) or not records:
            raise ValueError("factor pool requires weighted alphas")
        alphas, weights = [], []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("factor pool member must be an object")
            weight = record.get("weight")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not isfinite(weight):
                raise ValueError("factor pool weights must be finite numbers")
            alphas.append(Alpha(record.get("name"), record.get("formula")))
            weights.append(float(weight))
        if not any(weights):
            raise ValueError("factor pool weights must not all be zero")
        engine = AlphaEngine(alphas)
        if engine.min_bars > warmup:
            raise ValueError("factor pool warmup is shorter than a member lookback")
        return cls(tuple(alphas), tuple(weights), train_end, warmup, minimum, version, raw)

    @property
    def identifier(self) -> str:
        """
        @brief 返回冻结池的标识。
        """
        return sha256(self.snapshot).hexdigest()

    @property
    def train_end_exclusive(self) -> str:
        """
        @brief 保留原始时区，防止调用方覆盖筛选边界。
        """
        return json.loads(self.snapshot)["sample"]["train_end_exclusive"]

    def filter_warmup(self, factors: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
        """
        @brief 训练时保留每个成员列，使用与筛选阶段相同的逐股预热长度。

        @param factors (pl.DataFrame)
        @param market (pl.DataFrame)
        """
        keys = ["datetime", "vt_symbol"]
        eligible = with_history_counts(market.select(keys)).filter(
            pl.col("history_bars") >= self.warmup_bars
        )
        return factors.join(eligible.select(keys), on=keys, how="semi")

    def merge_definitions(self, definitions: Sequence[Alpha | AlphaDefinition]) -> tuple[Alpha | AlphaDefinition, ...]:
        """
        @brief 将冻结池的定义与额外因子配置合并。

        @param definitions (Sequence[Alpha | AlphaDefinition])
        """
        merged = {item.name: item for item in definitions}
        if len(merged) != len(definitions):
            raise ValueError("alpha names must be unique")
        for alpha in self.alphas:
            existing = merged.get(alpha.name)
            if existing is not None and existing != alpha:
                raise ValueError(f"pool member conflicts with registered alpha: {alpha.name}")
            merged[alpha.name] = alpha
        return tuple(merged.values())

    def combine(self, samples: Sequence[AlphaSample], name: str) -> list[AlphaSample]:
        """
        @brief Apply frozen weights to a complete, finite, single-timestamp sample.

        @param samples (Sequence[AlphaSample])
        @param name (str)
        """
        if len(samples) < self.min_assets or len({item.symbol for item in samples}) != len(samples):
            raise ValueError("factor pool requires enough unique cross-sectional samples")
        if len({item.datetime for item in samples}) != 1:
            raise ValueError("factor pool samples must have one timestamp")
        if not all(isfinite(sample.close) and sample.close > 0 for sample in samples):
            raise ValueError("factor pool requires finite positive closing prices")
        if samples[0].datetime.date() < self.train_end:
            raise ValueError("factor pool cannot publish before its training boundary")
        if any(name in sample.features for sample in samples):
            raise ValueError(f"combined factor name conflicts with a registered factor: {name}")
        score = np.zeros(len(samples))
        for alpha, weight in zip(self.alphas, self.weights, strict=True):
            try:
                values = np.array([sample.features[alpha.name] for sample in samples], dtype=float)
            except KeyError as exc:
                raise ValueError(f"missing pool member value: {alpha.name}") from exc
            score += weight * normalize_cross_section(values)
        if not np.isfinite(score).all():
            raise ValueError("factor pool produced nonfinite combination values")
        return [
            AlphaSample(sample.symbol, sample.datetime, sample.close, {**sample.features, name: float(value)})
            for sample, value in zip(samples, score, strict=True)
        ]

    def metadata(self, name: str) -> dict:
        """
        @brief 汇总因子池的来源、训练边界及快照信息。

        @param name (str)
        """
        return {
            "name": name, "pool_id": self.identifier, "version": self.version,
            "train_end_exclusive": self.train_end.isoformat(), "warmup_bars": self.warmup_bars,
            "min_assets": self.min_assets, "frequency": "1d", "normalization": POOL_NORMALIZATION,
            "members": [{"name": alpha.name, "formula": alpha.formula, "weight": weight}
                        for alpha, weight in zip(self.alphas, self.weights, strict=True)],
        }
