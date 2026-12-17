"""Exercise the model worker through the real module event queues."""
from queue import Queue

import pytest

from vnpy.alpha.modeling.modeling_event_runtime import register_model_module, ModelResultReceiver
from modeling_data import model_frames
from vnpy.event.event_engine import ModuleEngine
from vnpy.event.event_event import EngineEvent, EventType


def test_frame_request_trains_configured_model_and_returns_event():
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
    from vnpy.app.app_runtime import ApplicationRuntime
    from vnpy.config.config_runtime_config import ParquetConfig, RuntimeConfig, RunMode

    config = RuntimeConfig(RunMode.PARQUET, ParquetConfig(root=str(tmp_path), start="2025-01-01", end="2025-04-30"),
                           raw={"modeling": {"enabled": True}})
    with ApplicationRuntime() as runtime:
        with pytest.raises(ValueError, match="requires history_batch"):
            runtime.run(config)


def test_application_starts_model_before_factor_calculation(tmp_path, monkeypatch):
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
            if event.event_type == EventType.FACTOR_BATCH_READY:
                assert event.get("factors") is factors
            posted.append((target, event.event_type, event.source))
            return original_post(target, event)
        monkeypatch.setattr(application.module_engine, "post_event", record_event)
        def calculate(frame, workers):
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
    from vnpy.factor.factor_history_batch_module import run_batch_via_events
    def fail(*args, **kwargs):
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
