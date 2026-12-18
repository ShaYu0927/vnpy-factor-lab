"""由全局 ModuleEngine 管理的行情模块，以及加载/刷新/清空请求接口。"""

import csv
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from math import isfinite
from pathlib import Path
from threading import RLock

from vnpy.common.common_logger import get_logger, log_table, print_table
from vnpy.config.config_runtime_config import ParquetConfig
from vnpy.event.event_base_module import BaseModule, make_module_entry
from vnpy.event.event_engine import ModuleEngine
from vnpy.event.event_event import EngineEvent, EventType
from .datafeed_data_market_store import MarketDataRequest, MarketDataStore, MarketLoadResult


MARKET_MODULE = "market"
DEFAULT_REQUEST_TIMEOUT = 300.0
MARKET_PREVIEW_ROWS = 5
_REGISTRATION_LOCK = RLock()


def _market_table_title(snapshot) -> str:
    """
    @brief 生成用于行情快照调试输出的表格标题。

    @param snapshot (MarketSnapshot)
    """
    frame = snapshot.frame
    return (
        f"全局行情表 | symbols={frame['vt_symbol'].n_unique():,} | "
        f"memory={frame.estimated_size('mb'):.2f} MiB\n"
        f"snapshot={snapshot.snapshot_id}\n"
        f"period={frame['datetime'].min()} ~ {frame['datetime'].max()}"
    )


class MarketDataModule(BaseModule):
    def handle(self, event: EngineEvent) -> None:
        """
        @brief 处理共享行情的加载、刷新和清空事件。

        @param event (EngineEvent)
        """
        if event.event_type not in (EventType.MARKET_LOAD_REQUEST, EventType.MARKET_CLEAR_REQUEST):
            return
        reply: Future = event.get("reply")
        # 超时且尚未开始的请求会被取消，不能再执行其加载/清空操作。
        if not reply.set_running_or_notify_cancel():
            return
        try:
            store: MarketDataStore = self.get_object("market_store")
            if event.event_type == EventType.MARKET_CLEAR_REQUEST:
                store.clear()
                self.set_state("snapshot_id", None)
                self.set_state("rows", 0)
                self.set_state("status", "empty")
                self.set_state("error", None)
                reply.set_result(None)
                return
            self.set_state("status", "loading")
            result = store.load(event.get("request"), reload=event.get("reload", False))
            self.set_state("snapshot_id", result.snapshot.snapshot_id)
            self.set_state("rows", result.snapshot.frame.height)
            self.set_state("status", "ready")
            self.set_state("error", None)
            self.set_state("load_count", self.get_state("load_count", 0) + int(not result.reused))
            self.set_state("reuse_count", self.get_state("reuse_count", 0) + int(result.reused))
            if not result.reused:
                log_table(
                    result.snapshot.frame, title=_market_table_title(result.snapshot),
                    logger=get_logger("market"), max_rows=MARKET_PREVIEW_ROWS,
                )
            reply.set_result(result)
        except Exception as exc:
            # A failed request must reach its caller without killing later retries.
            self.set_state("status", "failed")
            self.set_state("error", f"{type(exc).__name__}: {exc}")
            get_logger("market").error("[market/request] %s", exc)
            reply.set_exception(exc)


market_module_entry = make_module_entry(MarketDataModule)


def register_market_module(engine: ModuleEngine) -> MarketDataStore:
    """
    @brief 注册一次；同一个引擎中的后续研究轮次复用模块及行情。

    @param engine (ModuleEngine)
    """
    with _REGISTRATION_LOCK:
        if not engine.module_exists(MARKET_MODULE):
            if not engine.register_module(MARKET_MODULE, market_module_entry, queue_size=32):
                raise RuntimeError("could not register market module")
            engine.get_context(MARKET_MODULE).set_object("market_store", MarketDataStore())
        store = get_market_store(engine)
        if not engine.start_module(MARKET_MODULE):
            raise RuntimeError("could not start market module")
        return store


def get_market_store(engine: ModuleEngine) -> MarketDataStore:
    """
    @brief 其他模块通过引擎定位行情服务，无需从某一轮运行函数取行情。

    @param engine (ModuleEngine)
    """
    context = engine.get_context(MARKET_MODULE)
    store = context.get_object("market_store") if context is not None else None
    if not isinstance(store, MarketDataStore):
        raise RuntimeError("market module is not registered with a MarketDataStore")
    return store


def _request(engine: ModuleEngine, event_type: EventType, *, timeout: float = DEFAULT_REQUEST_TIMEOUT, **data):
    """
    @brief 向行情模块发出请求并等待处理结果。

    @param engine (ModuleEngine)
    @param event_type (EventType)
    @param timeout (float)
    @param data (Any) 附加到行情请求事件的关键字字段。
    """
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("market request timeout must be a positive finite number")
    node = engine.get_module(MARKET_MODULE)
    if node is not None and node.is_worker_thread():
        raise RuntimeError("market worker cannot synchronously wait for its own queue")
    with _REGISTRATION_LOCK:
        register_market_module(engine)
        reply = Future()
        if not engine.post_event(MARKET_MODULE, EngineEvent(
            event_type=event_type, source="history_batch", target=MARKET_MODULE,
            data={**data, "reply": reply},
        )):
            raise RuntimeError("market module rejected request")
    try:
        return reply.result(timeout=timeout)
    except FutureTimeoutError:
        # 业务函数自身也可能抛 TimeoutError；保留已完成请求的原始异常。
        if reply.done():
            return reply.result()
        cancelled = reply.cancel()
        detail = "cancelled before execution" if cancelled else "already running; it may still complete"
        raise TimeoutError(f"market request timed out after {timeout}s ({detail})") from None


def load_market_snapshot(engine: ModuleEngine, config: ParquetConfig, *, reload: bool = False, timeout: float = DEFAULT_REQUEST_TIMEOUT,) -> MarketLoadResult:
    """
    @brief 向行情模块投递加载请求 timeout 限制等待回复时间，不中断已开始的 I/O。

    @param engine (ModuleEngine)
    @param config (ParquetConfig)
    @param reload (bool)
    @param timeout (float)
    """
    return _request(engine, EventType.MARKET_LOAD_REQUEST,request=MarketDataRequest.from_config(config), reload=reload, timeout=timeout)


def clear_market_data(engine: ModuleEngine, *, timeout: float = DEFAULT_REQUEST_TIMEOUT) -> None:
    """
    @brief 显式清空行情，保留模块供下一次加载

    @param engine (ModuleEngine)
    @param timeout (float)
    """
    _request(engine, EventType.MARKET_CLEAR_REQUEST, timeout=timeout)


def print_market_table(engine: ModuleEngine, *, output_path: str | Path | None = None,
                       max_rows: int | None = None, page_size: int = 100) -> int:
    """
    @brief 分页打印全局行情表，max_rows=None 输出全部行；文件始终完整导出 TSV。

    保留本次快照引用，刷新或清空不会让打印过程切换到另一版行情。
    终端返回实际展示行数，文件导出返回总行数；所有列保持完整。

    @param engine (ModuleEngine)
    @param output_path (str | Path | None)
    @param max_rows (int | None)
    @param page_size (int)
    """
    snapshot = get_market_store(engine).snapshot()
    frame = snapshot.frame
    if output_path is None:
        return print_table(frame, title=_market_table_title(snapshot), max_rows=max_rows, page_size=page_size)
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, dialect="excel-tab", lineterminator="\n")
        writer.writerow(frame.columns)
        writer.writerows(frame.iter_rows())
    get_logger("market").info("行情表已导出 | rows=%s | path=%s", f"{frame.height:,}", target.resolve())
    return frame.height


def unregister_market_module(engine: ModuleEngine) -> None:
    """
    @brief 使排队请求失败，停止后清空并注销；停止超时则保留上下文供重试。

    @param engine (ModuleEngine)
    """
    with _REGISTRATION_LOCK:
        node = engine.get_module(MARKET_MODULE)
        if node is None:
            return
        store = get_market_store(engine)
        if not engine.unregister_module(MARKET_MODULE):
            raise RuntimeError("market module is still stopping; retry unregister after the active request finishes")
        store.clear()
