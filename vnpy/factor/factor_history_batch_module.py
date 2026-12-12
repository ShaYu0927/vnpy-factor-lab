"""Event-driven module for historical batch factor calculation."""
from queue import Empty, Queue
from threading import Lock
from uuid import uuid4
from datetime import datetime

import polars as pl

from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_event import EngineEvent, EventType
from .factor_history_batch import run_history_batch

FACTOR_BATCH_MODULE = "factor_batch"
_REGISTRATION_LOCK = Lock()


class HistoryBatchModule(BaseModule):
    """在因子工作线程中计算批次，并在因子就绪后通知模型模块。"""
    def handle(self, event: EngineEvent) -> None:
        if event.event_type != EventType.FACTOR_BATCH_REQUEST:
            return
        target = event.get("response_target") or event.source
        try:
            runtime = event.get("runtime")
            model_config = event.get("modeling", {})
            on_factors_ready = None
            if model_config.get("enabled", False):
                # 批量计算完成后，将已有的因子表和行情表交给模型训练。
                on_factors_ready = lambda factors, market, output: self._publish_factors(
                    factors, market, output, model_config
                )
            result = run_history_batch(
                runtime, event.get("options"), event.get("alpha_engine"),
                event.get("definitions"), module_engine=self.ctx.engine,
                evaluation=event.get("evaluation"), on_factors_ready=on_factors_ready,
            )
        except Exception as exc:
            # 携带原请求 ID 返回异常，让调用方识别对应的失败任务。
            self.set_state("latest_error", exc)
            self.post(target, EventType.FACTOR_BATCH_FAILED,
                      {"error": exc, "request_id": event.event_id})
            return
        self.set_state("latest_error", None)
        self.set_state("latest_result", result)
        self.post(target, EventType.FACTOR_BATCH_COMPLETED,
                  {"result": result, "request_id": event.event_id})

    def _publish_factors(self, factors, market, output, model_config):
        """发送因子和行情，等待本次模型训练完成后保存模型。"""
        from vnpy.alpha.modeling.modeling_event_runtime import MODEL_MODULE, ModelResultReceiver

        if not self.ctx.engine.is_module_started(MODEL_MODULE):
            raise RuntimeError("model module must be started before factor batch calculation")
        # 临时接收器接收模型的成功或失败事件，退出时会清理。
        with ModelResultReceiver(self.ctx.engine, timeout=model_config.get("timeout_seconds", 300)) as receiver:
            event = EngineEvent(
                event_type=EventType.FACTOR_BATCH_READY,
                source=self.name,
                data={"factors": factors, "market": market, "response_target": receiver.name,
                      "factor_train_end": model_config.get("factors", {}).get("train_end_exclusive")},
            )
            # 模型模块的 handle 方法接收事件并启动训练。
            if not self.ctx.engine.post_event(MODEL_MODULE, event):
                raise RuntimeError("model module rejected factor-ready event")
            # 按事件 ID 等待对应结果；训练失败或等待超时会向上抛出异常。
            result = receiver.wait(event.event_id)
        # 保存训练产物，并将样本数和测试指标加入批次摘要。
        model_path = output / "model.pkl"
        result.artifact.save(model_path)
        features = result.artifact.feature_names
        usable = factors.select("datetime", "vt_symbol", *features).filter(
            pl.all_horizontal([pl.col(name).is_finite().fill_null(False) for name in features])
        )
        predictions = result.artifact.predict_frame(usable)
        split = result.split.metadata
        valid_start = datetime.fromisoformat(split["valid_start"])
        test_start = datetime.fromisoformat(split["test_start"])
        predictions = predictions.with_columns(
            pl.when(pl.col("datetime") < pl.lit(valid_start).cast(predictions.schema["datetime"])).then(pl.lit("train"))
            .when(pl.col("datetime") < pl.lit(test_start).cast(predictions.schema["datetime"])).then(pl.lit("valid"))
            .otherwise(pl.lit("test")).alias("segment")
        )
        prediction_path = output / "predictions.parquet"
        predictions.write_parquet(prediction_path)
        predictions.write_csv(output / "predictions.csv")
        return {"model": {
            "name": model_config.get("model", {}).get("name", "linear"),
            "artifact": str(model_path),
            "training_samples": result.split.train.height,
            "test_samples": result.split.test.height,
            "predictions": str(prediction_path),
            "prediction_rows": predictions.height,
            "prediction_segment": "signal-date split; train predictions are in-sample; labels may be unavailable",
            "factor_train_end_exclusive": model_config.get("factors", {}).get("train_end_exclusive"),
        }}


history_batch_module_entry = make_module_entry(HistoryBatchModule)


def register_history_batch_module(engine):
    """注册并启动因子批量模块；锁防止并发重复注册。"""
    with _REGISTRATION_LOCK:
        if not engine.module_exists(FACTOR_BATCH_MODULE):
            if not engine.register_module(FACTOR_BATCH_MODULE, history_batch_module_entry, queue_size=32):
                raise RuntimeError("could not register history batch factor module")
        if not engine.is_module_started(FACTOR_BATCH_MODULE) and not engine.start_module(FACTOR_BATCH_MODULE):
            raise RuntimeError("could not start history batch factor module")


def run_batch_via_events(engine, runtime, options, alpha_engine, definitions, *, evaluation=None, modeling=None):
    """发送批量计算请求，并等待与该请求匹配的完成或失败事件。"""
    node = engine.get_module(FACTOR_BATCH_MODULE)
    # 工作线程不能等待自己处理请求，否则会发生死锁。
    if node is not None and node.is_worker_thread():
        raise RuntimeError("factor batch worker cannot wait for itself")
    register_history_batch_module(engine)
    # 每次请求使用独立的临时接收模块，避免不同批次的回复混淆。
    receiver = "factor_batch_reply_" + uuid4().hex
    replies = Queue()
    event = EngineEvent(EventType.FACTOR_BATCH_REQUEST, {
        "runtime": runtime, "options": options, "alpha_engine": alpha_engine,
        "definitions": definitions, "evaluation": evaluation, "response_target": receiver,
        "modeling": runtime.raw.get("modeling", {}) if modeling is None else modeling,
    }, source="application")

    def receive(ctx, response):
        if response.event_type in (EventType.FACTOR_BATCH_COMPLETED, EventType.FACTOR_BATCH_FAILED):
            replies.put(response)

    if not engine.register_module(receiver, receive, queue_size=2):
        raise RuntimeError("could not register factor batch response module")
    try:
        if not engine.start_module(receiver):
            raise RuntimeError("could not start factor batch response module")
        if not engine.post_event(FACTOR_BATCH_MODULE, event):
            raise RuntimeError("factor batch module rejected request")
        # 定期检查工作线程是否仍在运行，避免线程退出后一直等待。
        while True:
            try:
                response = replies.get(timeout=1)
                break
            except Empty:
                if not engine.is_module_started(FACTOR_BATCH_MODULE):
                    raise RuntimeError("factor batch module stopped before returning a result")
        if response.get("request_id") != event.event_id:
            raise RuntimeError("received an unrelated factor batch result event")
        if response.event_type == EventType.FACTOR_BATCH_FAILED:
            raise response.get("error")
        return response.get("result")
    finally:
        # 无论成功还是失败，都注销本次请求的临时接收模块。
        engine.unregister_module(receiver)
