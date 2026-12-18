"""Validate workflow dispatch, engine isolation, and application shutdown."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Thread

import polars as pl
import pytest

from vnpy import vnpy_main
from vnpy.app.app_env import env
from vnpy.app.app_runtime import ApplicationRuntime
from vnpy.config.config_runtime_config import ParquetConfig, RunMode, RuntimeConfig
from vnpy.datafeed.datafeed_data_market_module import get_market_store, load_market_snapshot
from vnpy.datafeed.datafeed_data_parquet_feed import ParquetDataFeed
from vnpy.factor.factor_realtime_module import RealtimeFactorModule


@pytest.fixture
def config(tmp_path):
    """
    @brief 为运行时测试生成配置。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    source = tmp_path / "market" / "SHSE_2026" / "dists_day_bar.parquet"
    source.parent.mkdir(parents=True)
    pl.DataFrame([
        {"trade_date": f"2026-01-{day:02d}", "symbol": f"SHSE.{600000 + asset}",
         "open": 10.0 + day + asset, "high": 11.0 + day + asset,
         "low": 9.0 + day + asset, "close": 10.0 + day + asset,
         "volume": 1000.0, "amount": 1000.0 * (10 + day + asset)}
        for day in (5, 6, 7) for asset in range(2)
    ]).write_parquet(source)
    return RuntimeConfig(
        mode=RunMode.PARQUET,
        parquet=ParquetConfig(
            root=str(source.parents[1]), start="2026-01-05", end="2026-01-07",
            markets="SHSE", batch_size=2,
        ),
        raw={"alphas": [{"name": "price", "formula": "close"}]},
        config_dir=tmp_path,
    )


def test_batch_dispatch_reuses_snapshot_and_shutdown_releases_it(config, monkeypatch):
    """
    @brief 验证历史批量计算复用行情快照，并在应用退出时释放。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    from pathlib import Path
    from vnpy.alpha.alpha_engine import AlphaEngine

    config.raw["history_batch"] = {"enabled": True, "output_root": "batch"}
    calls = []
    calculated = []
    original = ParquetDataFeed.load_frame
    original_calculate = AlphaEngine.calculate_parallel

    def load(self, **kwargs):
        """
        @brief 记录读取的行情目录并调用原加载方法。

        @param kwargs (Any) 可变关键字参数。
        """
        calls.append(self.root)
        return original(self, **kwargs)

    monkeypatch.setattr(ParquetDataFeed, "load_frame", load)
    def calculate(self, frame, **kwargs):
        """
        @brief 调用原批量计算方法并记录返回的结果。

        @param frame (pl.DataFrame)
        @param kwargs (Any) 可变关键字参数。
        """
        result = original_calculate(self, frame, **kwargs)
        calculated.append(result)
        return result

    monkeypatch.setattr(AlphaEngine, "calculate_parallel", calculate)
    with ApplicationRuntime() as application:
        first = application.run(config)
        store = get_market_store(application.module_engine)
        config.raw["alphas"] = [{"name": "double", "formula": "close * 2"}]
        second = application.run(config)
        assert not first["market_reused"]
        assert second["market_reused"]
        assert first["market_snapshot_id"] == second["market_snapshot_id"]
        assert len(calls) == 1
        factors = calculated[-1]
        assert factors.height == 6
        assert set(factors.columns) == {"datetime", "vt_symbol", "double"}
        assert factors["double"].min() == 30
        assert not list(Path(second["output"]).glob("*.parquet"))
        assert "factors_path" not in second
        assert store.snapshot().frame.height == 6

        # A separate application must not inherit this application's snapshot.
        with ApplicationRuntime() as independent:
            with pytest.raises(RuntimeError, match="not registered"):
                get_market_store(independent.module_engine)
    assert not application.module_engine.module_exists("market")
    with pytest.raises(RuntimeError, match="not been loaded"):
        store.snapshot()


def test_import_dispatch_writes_factors_without_starting_replay(config):
    """
    @brief 验证历史导入分支写出因子结果而无需启动回放。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    """
    config.raw["parquet_import"] = {
        "enabled": True, "root": str(config.config_dir / "imported"),
    }
    with ApplicationRuntime() as application:
        assert application.run(config) is None
        assert application.module_engine.list_modules() == []
    path = next((config.config_dir / "imported" / "imports").glob("*/factors.parquet"))
    factors = pl.read_parquet(path)
    assert factors.height == 6
    assert factors["price"].min() == 15


def test_replay_preserves_the_applications_market_service(config):
    """
    @brief 验证回放沿用应用持有的行情服务。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    """
    with ApplicationRuntime() as application:
        loaded = load_market_snapshot(application.module_engine, config.parquet)
        result = application.run(config)
        assert result["strategy_samples"] == 6
        assert application.module_engine.is_module_started("market")
        reused = load_market_snapshot(application.module_engine, config.parquet)
        assert reused.reused
        assert reused.snapshot.snapshot_id == loaded.snapshot.snapshot_id


@pytest.mark.parametrize(("failure", "message"), [
    ("register", "could not register replay module: strategy"),
    ("start", "could not start replay module: factor"),
    ("thread", "could not start module thread: factor"),
])
def test_replay_rolls_back_partial_startup_and_can_retry(config, monkeypatch, failure, message):
    """
    @brief 验证部分模块启动失败后正确回滚并允许重试。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    @param failure (str)
    @param message (str)
    """
    with ApplicationRuntime() as application:
        engine = application.module_engine
        snapshot = load_market_snapshot(engine, config.parquet).snapshot
        register = engine.register_module
        start = engine.start_module
        thread_start = Thread.start

        def register_module(name, *args, **kwargs):
            """
            @brief 跟踪运行时注册的模块。

            @param name (str)
            @param args (Any) 可变位置参数。
            @param kwargs (Any) 可变关键字参数。
            """
            if name == "strategy" and failure == "register":
                return False
            return register(name, *args, **kwargs)

        def start_module(name):
            """
            @brief 模拟模块启动并记录调用。

            @param name (str)
            """
            if name == "factor":
                assert engine.is_module_started("strategy")
                if failure == "start":
                    return False
            return start(name)

        def start_thread(thread):
            """
            @brief 模拟线程启动时的失败。

            @param thread (Thread)
            """
            if thread.name == "Module-factor" and failure == "thread":
                raise RuntimeError("failed to create test worker")
            return thread_start(thread)

        with monkeypatch.context() as patch:
            patch.setattr(engine, "register_module", register_module)
            patch.setattr(engine, "start_module", start_module)
            patch.setattr(Thread, "start", start_thread)
            with pytest.raises(RuntimeError, match=message):
                application.run(config)

        assert not engine.module_exists("factor")
        assert not engine.module_exists("strategy")
        assert engine.is_module_started("market")
        assert get_market_store(engine).snapshot().snapshot_id == snapshot.snapshot_id
        assert application.run(config)["strategy_samples"] == 6


def test_replay_worker_error_propagates_and_application_releases_market(config, monkeypatch):
    """
    @brief 验证回放工作线程的错误会向上抛出，且应用会释放行情资源。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    def fail(self, event):
        """
        @brief 模拟回放任务失败。

        @param event (EngineEvent)
        """
        raise ValueError("factor failed for test")

    monkeypatch.setattr(RealtimeFactorModule, "handle", fail)
    application = ApplicationRuntime()
    with pytest.raises(RuntimeError, match="factor failed for test"), application:
        load_market_snapshot(application.module_engine, config.parquet)
        store = get_market_store(application.module_engine)
        application.run(config)
    assert not application.module_engine.module_exists("market")
    assert not application.module_engine.is_module_started("factor")
    assert not application.module_engine.is_module_started("strategy")
    with pytest.raises(RuntimeError, match="not been loaded"):
        store.snapshot()


def test_entrypoint_loads_config_and_delegates_to_runtime(config, monkeypatch):
    """
    @brief 验证命令行入口读取配置并交给应用执行。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    result = []
    original = ApplicationRuntime.run

    def capture(self, runtime):
        """
        @brief 记录应用回放期间选用的行情快照。

        @param runtime (RuntimeConfig)
        """
        assert env.config is runtime
        assert env.config.parquet.start == config.parquet.start
        assert env.config.options.genetic_search is None
        assert env.config.options.evolution.population_size == 12
        assert env.settings.genetic_search.enabled is False
        with ThreadPoolExecutor(max_workers=1) as workers:
            assert workers.submit(lambda: env.settings.genetic_search.evolution.population_size).result() == 12
        result.append(original(self, runtime))

    monkeypatch.setattr(ApplicationRuntime, "run", capture)
    monkeypatch.chdir(config.config_dir)
    path = config.config_dir / "config_runtime.json"
    path.write_text(json.dumps({
        "mode": "parquet",
        "parquet": {"root": config.parquet.root, "start": config.parquet.start,
                    "end": config.parquet.end, "markets": "SHSE"},
        "genetic_search": {"enabled": False, "evolution": {"population_size": 12}},
        "alphas": config.raw["alphas"],
    }), encoding="utf-8")
    vnpy_main.main(path)
    assert len(result) == 1
    assert result[0]["bars"] == 6
    assert result[0]["strategy_samples"] == 6
    with pytest.raises(RuntimeError, match="not active"):
        _ = env.config


def test_runtime_environment_exposes_a_readonly_snapshot_and_clears_after_failure(config):
    """
    @brief 验证运行环境暴露只读配置并在失败后清理。

    @param config (RuntimeConfig) 由测试 fixture 生成的应用配置。
    """
    with pytest.raises(ValueError, match="workflow failed"), env.activate(config):
        settings = env.settings
        assert settings.alphas[0].name == "price"
        with pytest.raises(AttributeError, match="read-only"):
            settings.alphas[0].name = "other"
        with pytest.raises(AttributeError):
            _ = settings.missing
        with pytest.raises(RuntimeError, match="already active"), env.activate(config):
            pass
        config.raw["alphas"][0]["name"] = "other"
        assert settings.alphas[0].name == "price"
        raise ValueError("workflow failed")
    with pytest.raises(RuntimeError, match="not active"):
        _ = env.settings
    with env.activate(config):
        assert env.settings.alphas[0].name == "other"


def test_entrypoint_stops_logging_when_configuration_is_invalid(tmp_path, monkeypatch):
    """
    @brief 验证配置无效时仍会关闭日志。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    stopped = []
    monkeypatch.setattr(vnpy_main, "init_global_logger", lambda **kwargs: None)
    monkeypatch.setattr(vnpy_main, "shutdown_global_logger", lambda: stopped.append(True))
    with pytest.raises(FileNotFoundError):
        vnpy_main.main(tmp_path / "missing.json")
    assert stopped == [True]
