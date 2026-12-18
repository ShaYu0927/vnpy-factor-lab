"""Run the shared model workflow on existing effective factors or a frozen pool."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from vnpy.alpha.alpha_engine import AlphaEngine
from vnpy.alpha.alpha_pool import FrozenAlphaPool
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.config.config_runtime_config import DEFAULT_RUNTIME_CONFIG, load_runtime_config
from vnpy.datafeed.datafeed_data_market_module import load_market_snapshot

from .modeling_event_runtime import register_model_module, submit_factor_batch
from .modeling_output import save_training


def _json(path: Path, payload):
    """
    @brief 将训练结果转换为可写入 JSON 的值。

    @param path (Path)
    @param payload (dict)
    """
    def clean(value):
        """
        @brief 递归清理 JSON 内容中的非有限浮点值。

        @param value (object)
        """
        if isinstance(value, dict):
            return {str(key): clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        return value

    path.write_text(
        json.dumps(clean(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _market(engine, path, settings, context):
    """
    @brief 从配置文件或行情源加载实验所用的行情表。

    @param engine (ModuleEngine)
    @param path (Path)
    @param settings (Mapping[str, Any])
    @param context (dict[str, Any])
    """
    if "file" in settings:
        source = (path.parent / Path(settings["file"]).expanduser()).resolve()
        context["market_file"] = str(source)
        return pl.read_parquet(source)
    runtime = load_runtime_config(path.parent / Path(settings.get("runtime_config", path)).expanduser())
    context["market_runtime_config"] = runtime.raw
    return load_market_snapshot(engine, runtime.parquet).snapshot.frame


def _factors(base, settings, pool_path, market, output, context):
    """
    @brief 读取预计算因子表或根据冻结因子池计算因子。

    @param base (Path)
    @param settings (Mapping[str, Any])
    @param pool_path (str | Path | None)
    @param market (pl.DataFrame)
    @param output (Path)
    @param context (dict[str, Any])
    """
    selected = pool_path or settings.get("pool")
    if selected:
        source = (base / Path(selected).expanduser()).resolve()
        pool = FrozenAlphaPool.load(source)
        (output / "pool.snapshot.json").write_bytes(pool.snapshot)
        context["factor_pool"] = {"path": str(source), "sha256": pool.identifier}
        factors = AlphaEngine(pool.alphas).calculate_parallel(market)
        return pool.filter_warmup(factors, market), pool.train_end_exclusive
    if settings.get("file"):
        source = (base / Path(settings["file"]).expanduser()).resolve()
        context["factors_file"] = str(source)
        return pl.read_parquet(source), settings.get("train_end_exclusive")
    raise ValueError("provide --pool PATH, factors.pool, or factors.file for existing effective factors")


def _train(engine, path, config, pool_path, output, context):
    """
    @brief 调用共享模型事件流程并保存训练产物。

    @param engine (ModuleEngine)
    @param path (Path)
    @param config (dict[str, Any])
    @param pool_path (str | Path | None)
    @param output (Path)
    @param context (dict[str, Any])
    """
    market = _market(engine, path, config.get("market", {}), context)
    factors, boundary = _factors(path.parent, config.get("factors", {}), pool_path, market, output, context)
    register_model_module(engine, config)
    try:
        result = submit_factor_batch(
            engine, factors, market, source="experiment", config=config, factor_train_end=boundary,
        )
    except RuntimeError as exc:
        # Preserve the Python experiment API's original validation exceptions.
        if exc.__cause__ is not None:
            raise exc.__cause__ from None
        raise
    metadata = result.artifact.metadata
    context.update(
        feature_names=metadata["daily_features"], window_size=metadata["window_size"],
        training_info=metadata["training_info"], factor_selection_boundary_verified=boundary is not None,
        rows={"market": market.height, "factors": factors.height, "train": result.split.train.height,
              "valid": result.split.valid.height, "test": result.split.test.height},
    )
    metadata.update(model=config["model"]["name"], source={**context, "status": "complete"})
    save_training(result, output)


def run_experiment(
    config_path: str | Path,
    *,
    pool_path: str | Path | None = None,
    model_name: str | None = None,
    output_root: str | Path | None = None,
) -> Path:
    """
    @brief 运行一次独立模型实验并记录其状态及输出。

    @param config_path (str | Path)
    @param pool_path (str | Path | None)
    @param model_name (str | None)
    @param output_root (str | Path | None)
    """
    path = Path(config_path).expanduser().resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("config must be an object")
    raw = document.get("modeling", document)
    if not isinstance(raw, dict):
        raise ValueError("modeling config must be an object")

    model = {"name": "transformer", **raw.get("model", {})}
    if model_name is not None:
        model["name"] = model_name
    config = {**raw, "model": model}
    root = (
        Path(output_root).expanduser() if output_root is not None
        else path.parent / Path(raw.get("output_root", "../data/model_experiments")).expanduser()
    ).resolve()
    root.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("model_%Y%m%dT%H%M%SZ_")
    output = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
    context = {"status": "running", "mode": "shared_model_workflow", "config": config, "model": model}
    _json(output / "manifest.json", context)
    try:
        with ApplicationRuntime() as application:
            _train(application.module_engine, path, config, pool_path, output, context)
        context["status"] = "complete"
    except Exception as exc:
        context.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        _json(output / "manifest.json", context)
    return output


def main():
    """
    @brief 解析命令行参数并启动多因子模型实验。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_RUNTIME_CONFIG))
    parser.add_argument("--pool", help="Existing pool.json; no factor search is run")
    parser.add_argument("--model", choices=["transformer"])
    parser.add_argument("--output-root")
    args = parser.parse_args()
    output = run_experiment(
        args.config,
        pool_path=args.pool,
        model_name=args.model,
        output_root=args.output_root,
    )
    print(f"Model experiment: {output}")


if __name__ == "__main__":
    main()
