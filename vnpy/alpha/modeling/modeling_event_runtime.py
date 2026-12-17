"""Register the model worker and request training through module events."""
from queue import Queue, Empty
from threading import Lock
from uuid import uuid4

from vnpy.event.event_event import EngineEvent, EventType
from .modeling_module import model_module_entry

MODEL_MODULE = "model"
_REGISTRATION_LOCK = Lock()


def register_model_module(engine, config=None):
    with _REGISTRATION_LOCK:
        if not engine.module_exists(MODEL_MODULE):
            if not engine.register_module(MODEL_MODULE, model_module_entry, queue_size=32):
                raise RuntimeError("could not register model module")
        if config is not None:
            engine.get_context(MODEL_MODULE).set_config("modeling", dict(config))
        if not engine.is_module_started(MODEL_MODULE) and not engine.start_module(MODEL_MODULE):
            raise RuntimeError("could not start model module")


class ModelResultReceiver:
    """Temporary result-event endpoint for a batch run."""

    def __init__(self, engine, timeout=300):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout < float("inf"):
            raise ValueError("model timeout must be a positive finite number")
        self.engine, self.timeout = engine, timeout
        self.name = "model_reply_" + uuid4().hex
        self.replies = Queue()

    def __enter__(self):
        if not self.engine.register_module(self.name, self._receive, queue_size=32):
            raise RuntimeError("could not register model response module")
        if not self.engine.start_module(self.name):
            self.engine.unregister_module(self.name)
            raise RuntimeError("could not start model response module")
        return self

    def _receive(self, ctx, event):
        if event.event_type in (EventType.MODEL_TRAINED, EventType.MODEL_FAILED):
            self.replies.put(event)

    def wait(self, request_id, *, summary=False):
        try:
            response = self.replies.get(timeout=self.timeout)
        except Empty:
            raise TimeoutError("model training timed out; the worker may still be running") from None
        if response.get("request_id") != request_id:
            raise RuntimeError("received an unrelated model result event")
        if response.event_type == EventType.MODEL_FAILED:
            raise RuntimeError("model training failed") from response.get("error")
        return response.get("summary" if summary else "result")

    def __exit__(self, *args):
        self.engine.unregister_module(self.name)


def submit_factor_batch(engine, factors, market, *, source, config, factor_train_end, output=None):
    """通过事件提交本批因子。指定输出目录时由模型模块预测并返回文件摘要。"""
    node = engine.get_module(MODEL_MODULE)
    if node is None or not engine.is_module_started(MODEL_MODULE):
        raise RuntimeError("model module must be started before factor batch calculation")
    if node.is_worker_thread():
        raise RuntimeError("model worker cannot wait for itself")
    with ModelResultReceiver(engine, timeout=config.get("timeout_seconds", 300)) as receiver:
        event = EngineEvent(EventType.FACTOR_BATCH_READY, {
            "factors": factors, "market": market, "response_target": receiver.name,
            "factor_train_end": factor_train_end, "config": config, "output": output,
        }, source=source)
        if not engine.post_event(MODEL_MODULE, event):
            raise RuntimeError("model module rejected factor-ready event")
        return receiver.wait(event.event_id, summary=output is not None)
