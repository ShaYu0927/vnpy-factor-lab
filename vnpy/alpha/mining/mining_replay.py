"""Select genetic candidates for callers that need a frozen set of formulas."""

from __future__ import annotations

from dataclasses import asdict
import polars as pl

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.mining.ga.ga_population import Individual
from vnpy.alpha.mining.mining_diversity import TrainingDiversity
from vnpy.alpha.mining.mining_schema import tree_fingerprint
from vnpy.config.config_workflow_options import (
    parse_genetic_replay_config as parse_genetic_replay_config,
)


def select_replay_alphas(candidates: tuple[Individual, ...], fixed: tuple[Alpha, ...], select_top: int, *, diversity: TrainingDiversity | None = None, threshold: float = 0.9, audit: list[dict] | None = None,) -> tuple[tuple[Alpha, ...], list[dict]]:
    """
    @brief Use training fitness alone; retain its direction in each exported formula.

    @param candidates (tuple[Individual, ...])
    @param fixed (tuple[Alpha, ...])
    @param select_top (int)
    @param diversity (TrainingDiversity | None)
    @param threshold (float)
    @param audit (list[dict] | None)
    """
    fingerprints = {tree_fingerprint(alpha.parse()) for alpha in fixed}
    names = {alpha.name for alpha in fixed}
    selected = []
    records = []
    for item in sorted(candidates, key=lambda item: (-item.fitness.score, item.candidate.fingerprint),):
        fitness = item.fitness
        if fitness.outcome != "scored" or fitness.score <= 0 or fitness.direction not in {-1, 1}:
            continue
        if item.candidate.fingerprint in fingerprints:
            continue
        alpha = item.candidate.to_alpha()
        values = None
        similarity, closest, days = None, None, 0
        if diversity is not None:
            try:
                values = diversity.calculate(alpha)
                similarity, closest, days = diversity.compare(values)
            except (ValueError, pl.exceptions.PolarsError) as exc:
                if audit is not None:
                    audit.append({"formula": alpha.formula, "reason": "calculation_error", "error": str(exc)})
                continue
            if similarity is None or similarity >= threshold:
                if audit is not None:
                    audit.append({"formula": alpha.formula, "reason": "insufficient_overlap" if similarity is None else "correlated", "closest": closest, "absolute_correlation": similarity, "days": days})
                continue
        if fitness.direction == -1:
            alpha = Alpha(alpha.name, f"0 - ({alpha.formula})")
        if alpha.name in names:
            raise ValueError(f"selected alpha name conflicts with fixed alpha: {alpha.name}")
        names.add(alpha.name)
        fingerprints.add(item.candidate.fingerprint)
        selected.append(alpha)
        if diversity is not None:
            diversity.add(alpha.name, values)
        records.append({
            "name": alpha.name, "formula": alpha.formula,
            "source_formula": item.candidate.formula,
            "fingerprint": item.candidate.fingerprint,
            "origin": item.origin, "parents": list(item.parents),
            "generation": item.candidate.batch, "training": asdict(fitness),
            **({"diversity": {"closest": closest, "absolute_correlation": similarity, "days": days}} if diversity is not None else {}),
        })
        if len(selected) == select_top:
            break
    if not selected:
        raise ValueError("genetic search produced no new candidates with positive training fitness")
    definitions = fixed + tuple(selected)
    AlphaEngine(definitions)
    return definitions, records
