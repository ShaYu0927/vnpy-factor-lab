"""Register the model worker and request training through module events."""
from queue import Queue, Empty
from threading import Lock
from uuid import uuid4

from vnpy.event.event_event import EventType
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

    def wait(self, request_id):
        try:
            response = self.replies.get(timeout=self.timeout)
        except Empty:
            raise TimeoutError("model training timed out; the worker may still be running") from None
        if response.get("request_id") != request_id:
            raise RuntimeError("received an unrelated model result event")
        if response.event_type == EventType.MODEL_FAILED:
            raise RuntimeError("model training failed") from response.get("error")
        return response.get("result")

    def __exit__(self, *args):
        self.engine.unregister_module(self.name)
