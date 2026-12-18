"""Exercise the model worker through the real module event queues."""
from queue import Queue

import pytest

from vnpy.alpha.modeling.modeling_event_runtime import register_model_module, ModelResultReceiver
from modeling_data import model_frames
from vnpy.event.event_engine import ModuleEngine
from vnpy.event.event_event import EngineEvent, EventType


def test_frame_request_trains_configured_model_and_returns_event():
    """
    @brief 验证表格请求会训练配置指定的模型并通过事件回复。
    """
    engine = ModuleEngine()
    factors, market = model_frames()
    try:
        register_model_module(engine, {
            "model": {"name": "transformer", "parameters": {"window_size": 4, "epochs": 1}},
            "backtest": None,
        })
        assert engine.get_context("model").get_state("latest_result") is None
        with ModelResultReceiver(engine, timeout=30) as receiver:
            event = EngineEvent(EventType.FACTOR_BATCH_READY,
                                {"factors": factors, "market": market, "response_target": receiver.name},
                                source="factor")
            assert engine.post_event("model", event)
            result = receiver.wait(event.event_id)
        assert result.artifact.model.window_size == 4
        assert result.split.train.height > 0
        assert result.split.test.height > 0
        assert engine.module_exists("model")
        assert all(not name.startswith("model_reply_") for name in engine.list_modules())
    finally:
        engine.stop_all()


def test_failure_event_correlates_and_requester_sees_cause():
    """
    @brief 验证失败事件保留请求标识和异常原因。
    """
    engine = ModuleEngine()
    factors, market = model_frames()
    try:
        register_model_module(engine, {"model": {"name": "unknown"}, "backtest": None})
        with ModelResultReceiver(engine, timeout=30) as receiver:
            event = EngineEvent(EventType.FACTOR_BATCH_READY,
                                {"factors": factors, "market": market, "response_target": receiver.name},
                                source="factor")
            assert engine.post_event("model", event)
            with pytest.raises(RuntimeError, match="model training failed") as error:
                receiver.wait(event.event_id)
        assert isinstance(error.value.__cause__, ValueError)
        assert "unknown model" in str(error.value.__cause__)
    finally:
        engine.stop_all()


def test_model_module_sends_correlated_failure_event():
    """
    @brief 验证模型模块为失败请求发送可关联的异常事件。
    """
    engine = ModuleEngine()
    replies = Queue()
    try:
        register_model_module(engine)
        assert engine.register_module("caller", lambda ctx, event: replies.put(event))
        assert engine.start_module("caller")
        request = EngineEvent(EventType.MODEL_TRAIN_REQUEST, {"factors": None, "market": None}, source="caller")
        assert engine.post_event("model", request)
        response = replies.get(timeout=10)
        assert response.event_type == EventType.MODEL_FAILED
        assert response.data["request_id"] == request.event_id
    finally:
        engine.stop_all()


def test_history_batch_runs_model_via_events_and_saves_artifact(tmp_path, monkeypatch):
    """
    @brief 验证历史批次通过事件训练模型并保存产物。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    from types import SimpleNamespace
    from pathlib import Path
    import polars as pl
    from vnpy.config.config_runtime_config import ParquetConfig
    from vnpy.factor.factor_history_batch import HistoryBatchConfig
    from vnpy.factor.factor_history_batch_module import run_batch_via_events
    from vnpy.alpha.modeling.modeling_artifact import ModelArtifact

    factors, market = model_frames()
    snapshot = SimpleNamespace(frame=market, snapshot_id="test", load_seconds=0)
    monkeypatch.setattr("vnpy.factor.factor_history_batch.load_market_snapshot",
                        lambda *args: SimpleNamespace(snapshot=snapshot, reused=False))
    alpha = SimpleNamespace(definitions=[1, 2], calculate_parallel=lambda frame, workers: factors)
    runtime = SimpleNamespace(
        parquet=ParquetConfig(root=str(tmp_path), start="2025-01-01", end="2025-04-30"),
        raw={"modeling": {"enabled": True, "model": {"name": "transformer", "parameters": {"epochs": 1}}, "backtest": None}},
    )
    engine = ModuleEngine()
    try:
        register_model_module(engine, runtime.raw["modeling"])
        posted = []
        original_post = engine.post_event
        def record_event(target, event):
            """
            @brief 捕获历史批次向模型工作模块投递的事件。

            @param target (str)
            @param event (EngineEvent)
            """
            posted.append((target, event.event_type, event.source))
            return original_post(target, event)
        monkeypatch.setattr(engine, "post_event", record_event)
        summary = run_batch_via_events(engine, runtime, HistoryBatchConfig(1, str(tmp_path)), alpha, [])
        assert ("model", EventType.FACTOR_BATCH_READY, "factor_batch") in posted
        assert not any(kind == EventType.MODEL_TRAIN_REQUEST for _, kind, _ in posted)
        assert summary["model"]["name"] == "transformer"
        assert ModelArtifact.load(summary["model"]["artifact"]).model.training_info()["best_epoch"] == 1
        predictions = pl.read_parquet(summary["model"]["predictions"])
        assert predictions.height == factors.height - 19 * factors["vt_symbol"].n_unique()
        assert set(predictions["segment"].unique()) == {"train", "valid", "test"}
        assert predictions["datetime"].max() == factors["datetime"].max()
        assert predictions["prediction"].is_finite().all()
        assert (Path(summary["output"]) / "predictions.csv").exists()
        assert engine.module_exists("model")
    finally:
        engine.stop_all()


def test_factor_selection_boundary_reaches_model_worker():
    """
    @brief 验证因子筛选日期边界传给模型工作模块。
    """
    engine = ModuleEngine()
    factors, market = model_frames()
    try:
        register_model_module(engine, {"model": {"name": "transformer", "parameters": {"epochs": 1}}})
        with ModelResultReceiver(engine, timeout=30) as receiver:
            event = EngineEvent(EventType.FACTOR_BATCH_READY, {
                "factors": factors, "market": market, "response_target": receiver.name,
                "factor_train_end": "2099-01-01T00:00:00",
            }, source="factor")
            assert engine.post_event("model", event)
            with pytest.raises(RuntimeError, match="model training failed") as error:
                receiver.wait(event.event_id)
            assert "factor selection used data beyond" in str(error.value.__cause__)
    finally:
        engine.stop_all()


def test_runtime_rejects_unsupported_event_model_source(tmp_path):
    """
    @brief 验证运行时拒绝不支持的模型事件来源。

    @param tmp_path (Path) pytest 提供的临时目录。
    """
    from vnpy.app.app_runtime import ApplicationRuntime
    from vnpy.config.config_runtime_config import ParquetConfig, RuntimeConfig, RunMode

    config = RuntimeConfig(RunMode.PARQUET, ParquetConfig(root=str(tmp_path), start="2025-01-01", end="2025-04-30"),
                           raw={"modeling": {"enabled": True}})
    with ApplicationRuntime() as runtime:
        with pytest.raises(ValueError, match="requires history_batch"):
            runtime.run(config)


def test_application_starts_model_before_factor_calculation(tmp_path, monkeypatch):
    """
    @brief 验证历史因子计算启动前模型工作模块已就绪。

    @param tmp_path (Path) pytest 提供的临时目录。
    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    from pathlib import Path
    from types import SimpleNamespace
    from vnpy.app.app_runtime import ApplicationRuntime
    from vnpy.config.config_runtime_config import ParquetConfig, RuntimeConfig, RunMode

    factors, market = model_frames()
    snapshot = SimpleNamespace(frame=market, snapshot_id="test", load_seconds=0)
    monkeypatch.setattr("vnpy.factor.factor_history_batch.load_market_snapshot",
                        lambda *args: SimpleNamespace(snapshot=snapshot, reused=False))
    monkeypatch.setattr("vnpy.alpha.mining.mining_runtime.prepare_runtime_alphas",
                        lambda config: SimpleNamespace(as_config=lambda: [{"name": "factor_1", "formula": "close"}],
                                                       definitions=["factor_1"]))
    config = RuntimeConfig(
        RunMode.PARQUET, ParquetConfig(root=str(tmp_path), start="2025-01-01", end="2025-04-30"),
        raw={"history_batch": {"enabled": True, "output_root": str(tmp_path)},
             "modeling": {"enabled": True, "model": {"name": "transformer", "parameters": {"epochs": 1}}, "backtest": None}},
        config_dir=tmp_path,
    )
    with ApplicationRuntime() as application:
        from threading import current_thread
        posted = []
        original_post = application.module_engine.post_event
        def record_event(target, event):
            """
            @brief 记录应用各阶段提交的模型事件。

            @param target (str)
            @param event (EngineEvent)
            """
            if event.event_type == EventType.FACTOR_BATCH_READY:
                assert event.get("factors") is factors
            posted.append((target, event.event_type, event.source))
            return original_post(target, event)
        monkeypatch.setattr(application.module_engine, "post_event", record_event)
        def calculate(frame, workers):
            """
            @brief 记录因子计算开始时模型模块的状态。

            @param frame (pl.DataFrame)
            @param workers (int)
            """
            assert current_thread().name == "Module-factor_batch"
            assert application.module_engine.is_module_started("model")
            assert application.module_engine.get_context("model").get_state("latest_result") is None
            return factors
        monkeypatch.setattr("vnpy.app.app_runtime.AlphaEngine",
                            lambda definitions: SimpleNamespace(definitions=definitions, calculate_parallel=calculate))
        summary = application.run(config)
        assert "factor_file" not in summary
        assert not (Path(summary["output"]) / "factors.parquet").exists()
        assert summary["model"]["name"] == "transformer"
        request = ("factor_batch", EventType.FACTOR_BATCH_REQUEST, "application")
        ready = ("model", EventType.FACTOR_BATCH_READY, "factor_batch")
        assert posted.index(request) < posted.index(ready)
        assert any(kind == EventType.FACTOR_BATCH_COMPLETED and source == "factor_batch"
                   for _, kind, source in posted)


def test_factor_batch_failure_returns_to_runtime(monkeypatch):
    """
    @brief 验证历史因子批次计算失败会反馈给运行时。

    @param monkeypatch (pytest.MonkeyPatch) 用于替换依赖并在测试结束后恢复的 pytest fixture。
    """
    from vnpy.factor.factor_history_batch_module import run_batch_via_events
    def fail(*args, **kwargs):
        """
        @brief 模拟历史因子批次计算失败。

        @param args (Any) 可变位置参数。
        @param kwargs (Any) 可变关键字参数。
        """
        raise ValueError("factor calculation failed")
    monkeypatch.setattr("vnpy.factor.factor_history_batch_module.run_history_batch", fail)
    from types import SimpleNamespace
    engine = ModuleEngine()
    try:
        with pytest.raises(ValueError, match="factor calculation failed"):
            run_batch_via_events(engine, SimpleNamespace(raw={}), None, None, None)
        assert isinstance(engine.get_context("factor_batch").get_state("latest_error"), ValueError)
    finally:
        engine.stop_all()
