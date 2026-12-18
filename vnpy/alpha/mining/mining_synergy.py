"""Run existing GA candidates through a training-only synergistic alpha pool."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import tempfile

from vnpy.alpha.mining.ga.ga_population import Individual
from vnpy.alpha.mining.mining_evolution import search
from vnpy.alpha.mining.mining_pool import PoolConfig
from vnpy.alpha.mining.mining_workflow import _write_json
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config


def run_synergy(
    config_path: str | Path, *, pool_config: PoolConfig | None = None,
    output_root: str | Path | None = None,
) -> Path:
    """
    @brief Use runtime market/search settings without starting replay or strategies.

    @param config_path (str | Path)
    @param pool_config (PoolConfig | None)
    @param output_root (str | Path | None)
    """
    runtime = load_runtime_config(config_path)
    evolution = runtime.options.evolution
    config = pool_config or PoolConfig()
    root = Path(output_root) if output_root is not None else runtime.config_dir / "../data/alpha_synergy"
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(
        prefix=datetime.now(timezone.utc).strftime("synergy_%Y%m%dT%H%M%SZ_"), dir=root,
    ))
    manifest = {
        "status": "running", "mode": "ga_candidate_pool_selection", "runtime": runtime.raw,
        "evolution": asdict(evolution), "pool_config": asdict(config),
        "label": {"period": evolution.period, "entry_offset": evolution.entry_offset},
        "selection": "fixed training sample only; no holdout feedback; GA parent fitness unchanged",
        "inference_ready": False,
    }
    _write_json(output / "manifest.json", manifest)

    def progress(generation: int, created: list[Individual], summary: dict) -> None:
        """
        @brief 记录协同池研究的遗传搜索进度。

        @param generation (int)
        @param created (list[Individual])
        @param summary (dict)
        """
        _write_json(output / f"generation_{generation:03d}.json", {
            "summary": summary, "candidates": [item.record() for item in created],
        })

    try:
        result = search(runtime, evolution, evaluate_holdout=False,
                        on_generation=progress, pool_config=config)
        pool = result.pool
        if pool is None:
            raise RuntimeError("synergy search did not return a pool")
        pool["label"] = manifest["label"]
        pool["time_split"] = result.split.as_dict()
        _write_json(output / "pool.json", pool)
        if not pool["alphas"]:
            raise ValueError(f"no candidate improved the training pool; inspect {output / 'pool.json'}")
        manifest.update(status="complete", candidate_count=len(result.candidates),
                        pool_size=len(pool["alphas"]), metrics=pool["metrics"],
                        inference_ready=pool["inference_ready"],
                        time_split=result.split.as_dict(), seed_admission=list(result.seed_admission),
                        seed_runs=list(result.seed_runs))
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _write_json(output / "manifest.json", manifest)
    return output


def main() -> None:
    """
    @brief 读取命令行参数并运行协同因子池研究。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--capacity", type=int, default=10)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--min-improvement", type=float, default=1e-6)
    parser.add_argument("--output-root")
    args = parser.parse_args()
    output = run_synergy(
        args.config, pool_config=PoolConfig(args.capacity, args.ridge, args.min_improvement),
        output_root=args.output_root,
    )
    print(f"Training-only synergy results: {output / 'pool.json'}")


if __name__ == "__main__":
    main()
