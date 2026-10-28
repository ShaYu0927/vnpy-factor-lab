"""Freeze genetic training winners and replay them on subsequent sessions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import tempfile

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_formula import Alpha
from vnpy.alpha.alpha_time_split import TimeSplitConfig
from vnpy.alpha.mining.ga.ga_config import EvolutionConfig
from vnpy.alpha.mining.ga.ga_population import Individual
from vnpy.alpha.mining.mining_config import SearchSpace, positive_int
from vnpy.alpha.mining.mining_evolution import search
from vnpy.alpha.mining.mining_schema import tree_fingerprint
from vnpy.alpha.mining.mining_workflow import _write_json
from vnpy.common.common_logger import get_logger
from vnpy.config.config_runtime_config import RuntimeConfig


@dataclass(frozen=True)
class GeneticReplayConfig:
    evolution: EvolutionConfig
    select_top: int
    output_root: str


def parse_genetic_replay_config(raw: object, config_dir: Path, time_split: TimeSplitConfig,) -> GeneticReplayConfig | None:
    if not isinstance(raw, dict):
        raise ValueError("genetic_search must be an object")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("genetic_search.enabled must be a boolean")
    if not enabled:
        return None
    if set(raw) - {"enabled", "evolution", "select_top", "output_root"}:
        raise ValueError("unknown genetic_search option")
    values = raw.get("evolution", {})
    if not isinstance(values, dict):
        raise ValueError("genetic_search.evolution must be an object")
    if "train_fraction" in values:
        raise ValueError("use time_split.train_fraction for genetic search")
    try:
        evolution = EvolutionConfig(train_fraction=time_split.train_fraction, **values)
    except TypeError as exc:
        raise ValueError(f"invalid genetic_search.evolution: {exc}") from exc
    select_top = raw.get("select_top", 5)
    positive_int("genetic_search.select_top", select_top)
    output = raw.get("output_root", "../data/alpha_evolution")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("genetic_search.output_root must be a nonempty path")
    root = Path(output).expanduser()
    if not root.is_absolute():
        root = config_dir / root
    return GeneticReplayConfig(evolution, select_top, str(root.resolve()))


def select_replay_alphas(candidates: tuple[Individual, ...], fixed: tuple[Alpha, ...], select_top: int,) -> tuple[tuple[Alpha, ...], list[dict]]:
    """Use training fitness alone; retain its direction in each exported formula."""
    fingerprints = {tree_fingerprint(alpha.parse()) for alpha in fixed}
    names = {alpha.name for alpha in fixed}
    selected = []
    records = []
    for item in sorted(
        candidates, key=lambda item: (-item.fitness.score, item.candidate.fingerprint),
    ):
        fitness = item.fitness
        if fitness.outcome != "scored" or fitness.score <= 0 or fitness.direction not in {-1, 1}:
            continue
        if item.candidate.fingerprint in fingerprints:
            continue
        alpha = item.candidate.to_alpha()
        if fitness.direction == -1:
            alpha = Alpha(alpha.name, f"0 - ({alpha.formula})")
        if alpha.name in names:
            raise ValueError(f"selected alpha name conflicts with fixed alpha: {alpha.name}")
        names.add(alpha.name)
        fingerprints.add(item.candidate.fingerprint)
        selected.append(alpha)
        records.append({
            "name": alpha.name, "formula": alpha.formula,
            "source_formula": item.candidate.formula,
            "fingerprint": item.candidate.fingerprint,
            "origin": item.origin, "parents": list(item.parents),
            "generation": item.candidate.batch, "training": asdict(fitness),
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
    raw = runtime.raw.get("alphas", [])
    if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
        raise ValueError("alphas must be a list of name/formula objects")
    fixed = tuple(Alpha(**item) for item in raw)
    fixed_engine = AlphaEngine(fixed)
    if fixed_engine.requires_cross_section and not (runtime.parquet.symbols or "").strip():
        raise ValueError("cross-sectional replay requires an explicit parquet.symbols universe")
    space = SearchSpace(**runtime.raw.get("expression_iteration", {}).get("search_space", {}))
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

    def progress(generation: int, created: list[Individual], summary: dict) -> None:
        logger.info("[genetic/generation] %s", summary)
        _write_json(output / f"generation_{generation:03d}.json", {
            "summary": summary, "candidates": [item.record() for item in created],
        })

    try:
        result = search(
            runtime, options.evolution, search_space=space,
            evaluate_holdout=False, on_generation=progress,
        )
        definitions, selected = select_replay_alphas(result.candidates, fixed, options.select_top)
        alphas = [{"name": alpha.name, "formula": alpha.formula} for alpha in definitions]
        manifest.update(
            status="replaying", time_split=result.split.as_dict(),
            candidates=len(result.candidates), selected=selected,
            seed_admission=list(result.seed_admission),
            seed_runs=list(result.seed_runs),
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
        from vnpy.alpha.modeling.modeling_evaluation_config import parse_evaluation_config
        evaluation = parse_evaluation_config(
            runtime.raw.get("factor_evaluation", {}), runtime.config_dir,
            time_split=runtime.time_split,
        )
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
