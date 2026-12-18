"""Event-driven module for historical batch factor calculation."""
from functools import partial
from queue import Empty, Queue
from threading import Lock
from uuid import uuid4

from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_event import EngineEvent, EventType
from .factor_history_batch import run_history_batch

FACTOR_BATCH_MODULE = "factor_batch"
_REGISTRATION_LOCK = Lock()


class HistoryBatchModule(BaseModule):
    """在因子工作线程中计算批次，并在因子就绪后通知模型模块。"""
    def handle(self, event: EngineEvent) -> None:
        """
        @brief 读取历史因子计算事件并执行批量计算。

        @param event (EngineEvent)
        """
        if event.event_type != EventType.FACTOR_BATCH_REQUEST:
            return
        target = event.get("response_target") or event.source
        try:
            runtime = event.get("runtime")
            model_config = event.get("modeling", {})
            pool = event.get("pool")
            on_factors_ready = None
            if model_config.get("enabled", False):
                # 批量计算完成后，将已有的因子表和行情表交给模型训练。
                on_factors_ready = partial(
                    self._publish_factors, model_config=model_config,
                    factor_train_end=pool.train_end_exclusive if pool else
                    model_config.get("factors", {}).get("train_end_exclusive"),
                )
            result = run_history_batch(
                runtime, event.get("options"), event.get("alpha_engine"),
                event.get("definitions"), module_engine=self.ctx.engine,
                evaluation=event.get("evaluation"), on_factors_ready=on_factors_ready, pool=pool,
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

    def _publish_factors(self, factors, market, output, *, model_config, factor_train_end):
        """
        @brief 发送当前批次的因子、行情和配置，接收模型模块的输出摘要。

        @param factors (pl.DataFrame)
        @param market (pl.DataFrame)
        @param output (Path)
        @param model_config (Mapping[str, Any])
        @param factor_train_end (str | None)
        """
        from vnpy.alpha.modeling.modeling_event_runtime import submit_factor_batch

        return submit_factor_batch(
            self.ctx.engine, factors, market, source=self.name, config=model_config,
            factor_train_end=factor_train_end, output=output,
        )


history_batch_module_entry = make_module_entry(HistoryBatchModule)


def register_history_batch_module(engine):
    """
    @brief 注册并启动因子批量模块；锁防止并发重复注册。

    @param engine (ModuleEngine)
    """
    with _REGISTRATION_LOCK:
        if not engine.module_exists(FACTOR_BATCH_MODULE):
            if not engine.register_module(FACTOR_BATCH_MODULE, history_batch_module_entry, queue_size=32):
                raise RuntimeError("could not register history batch factor module")
        if not engine.is_module_started(FACTOR_BATCH_MODULE) and not engine.start_module(FACTOR_BATCH_MODULE):
            raise RuntimeError("could not start history batch factor module")


def run_batch_via_events(engine, runtime, options, alpha_engine, definitions, *, evaluation=None, modeling=None, pool=None):
    """
    @brief 发送批量计算请求，并等待与该请求匹配的完成或失败事件。

    @param engine (ModuleEngine)
    @param runtime (RuntimeConfig)
    @param options (HistoryBatchConfig)
    @param alpha_engine (AlphaEngine)
    @param definitions (Sequence[dict])
    @param evaluation (FactorEvaluationConfig | None)
    @param modeling (Mapping[str, Any] | None)
    @param pool (FrozenAlphaPool | None)
    """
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
        "definitions": definitions, "evaluation": evaluation, "response_target": receiver, "pool": pool,
        "modeling": runtime.raw.get("modeling", {}) if modeling is None else modeling,
    }, source="application")

    def receive(ctx, response):
        """
        @brief 接收本次历史因子批次计算的事件回复。

        @param ctx (ModuleContext)
        @param response (EngineEvent)
        """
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
                    raise RuntimeError("factor batch module stopped before returning a result") from None
        if response.get("request_id") != event.event_id:
            raise RuntimeError("received an unrelated factor batch result event")
        if response.event_type == EventType.FACTOR_BATCH_FAILED:
            raise response.get("error")
        return response.get("result")
    finally:
        # 无论成功还是失败，都注销本次请求的临时接收模块。
        engine.unregister_module(receiver)
