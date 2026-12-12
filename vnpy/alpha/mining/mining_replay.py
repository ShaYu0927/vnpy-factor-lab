"""Freeze genetic training winners and replay them on subsequent sessions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import tempfile
import polars as pl

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.mining.ga.ga_population import Individual
from vnpy.alpha.mining.mining_evolution import search
from vnpy.alpha.mining.mining_diversity import TrainingDiversity
from vnpy.alpha.mining.mining_schema import tree_fingerprint
from vnpy.alpha.mining.mining_workflow import _write_json
from vnpy.common.common_logger import get_logger
from vnpy.config.config_runtime_config import RuntimeConfig
from vnpy.config.config_workflow_options import (
    GeneticReplayConfig,
    parse_genetic_replay_config as parse_genetic_replay_config,
)


def select_replay_alphas(candidates: tuple[Individual, ...], fixed: tuple[Alpha, ...], select_top: int, *, diversity: TrainingDiversity | None = None, threshold: float = 0.9, audit: list[dict] | None = None,) -> tuple[tuple[Alpha, ...], list[dict]]:
    """Use training fitness alone; retain its direction in each exported formula."""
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


def run_genetic_replay(runtime: RuntimeConfig, options: GeneticReplayConfig, *, replay: Callable[..., dict],) -> dict:
    """Search, persist frozen formulas, warm up and publish only holdout samples."""
    runtime = runtime.prepared()
    fixed = tuple(Alpha(**item) for item in runtime.options.alphas)
    fixed_engine = AlphaEngine(fixed)
    if fixed_engine.requires_cross_section and not (runtime.parquet.symbols or "").strip():
        raise ValueError("cross-sectional replay requires an explicit parquet.symbols universe")
    logger = get_logger("main.genetic_replay")
    root = Path(options.output_root)
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(
        prefix=datetime.now(timezone.utc).strftime("evolution_%Y%m%dT%H%M%SZ_"), dir=root,
    ))
    manifest = {
        "status": "searching", "runtime": runtime.raw,
        "evolution": asdict(options.evolution), "select_top": options.select_top,
        "selection": "positive training fitness only; no holdout feedback",
        "warmup": "read configured history; publish FACTOR events from holdout_start only",
    }
    _write_json(output / "manifest.json", manifest)

    known_candidates: dict[str, Individual] = {}

    def progress(generation: int, created: list[Individual], summary: dict) -> None:
        from vnpy.alpha.expression.expression_tree_format import describe_changes, format_tree

        visible_summary = {key: value for key, value in summary.items() if key != "random_state"}
        logger.info("[genetic/generation] %s", visible_summary)
        for item in created:
            parents = [known_candidates.get(key) for key in item.parents]
            parent_lines = [
                f"父代{index}: {parent.candidate.formula if parent else '未记录公式'} (标识={key})"
                for index, (key, parent) in enumerate(zip(item.parents, parents), 1)
            ]
            changes = describe_changes(parents[0].candidate.tree, item.candidate.tree) if parents and parents[0] else []
            logger.info(
                "[遗传候选] 种子=%s 代数=%s 来源=%s 标识=%s 训练评分=%s\n%s\n子代公式: %s\n相对父代1的变化: %s\n表达树:\n%s",
                item.seed_name or "—", summary.get("generation"), item.origin,
                item.candidate.fingerprint, item.fitness.score,
                "\n".join(parent_lines) if parent_lines else "无父代（种子或随机生成）",
                item.candidate.formula, "; ".join(changes) if changes else "无变化或无可比较父代",
                format_tree(item.candidate.tree),
            )
            known_candidates[item.candidate.fingerprint] = item

    try:
        result = search(
            runtime, options.evolution,
            evaluate_holdout=False, on_generation=progress,
            retain_training_market=options.diversity_threshold is not None,
        )
        audit = []
        diversity = TrainingDiversity(result.training_market, min_assets=options.evolution.min_assets, min_days=options.evolution.min_days) if result.training_market is not None else None
        definitions, selected = select_replay_alphas(result.candidates, fixed, options.select_top, diversity=diversity, threshold=options.diversity_threshold or 0.9, audit=audit)
        alphas = [{"name": alpha.name, "formula": alpha.formula} for alpha in definitions]
        manifest.update(
            status="replaying", time_split=result.split.as_dict(),
            candidates=len(result.candidates), selected=selected,
            seed_admission=list(result.seed_admission),
            seed_runs=list(result.seed_runs),
            diversity={"enabled": diversity is not None, "max_correlation": options.diversity_threshold, "rejected": audit},
        )
        _write_json(output / "alphas.selected.json", {
            "alphas": alphas, "selected": selected, "time_split": result.split.as_dict(),
        })
        _write_json(output / "manifest.json", manifest)
        logger.info(
            "[genetic/replay] frozen=%d fixed=%d holdout_start=%s output=%s",
            len(selected), len(fixed), result.split.holdout_start, output,
        )
        replay_result = replay(
            runtime.parquet, alphas=alphas, publish_from=result.split.holdout_start,
        )
        response = {
            "genetic_search": {"output": str(output), "selected": selected,
                               "time_split": result.split.as_dict(),
                               "candidates": len(result.candidates)},
            "replay": replay_result,
        }
        response["genetic_search"]["seed_runs"] = list(result.seed_runs)
        evaluation = runtime.options.factor_evaluation
        if evaluation is not None:
            from vnpy.alpha.modeling.modeling_runtime_evaluation import run_factor_evaluation
            response["evaluation"] = run_factor_evaluation(
                runtime, evaluation, AlphaEngine(definitions), alphas,
            )
        manifest.update(status="complete", result=response)
        return response
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json(output / "manifest.json", manifest)
