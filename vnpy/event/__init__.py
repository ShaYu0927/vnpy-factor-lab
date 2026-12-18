from collections import defaultdict
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Thread
from time import sleep
from typing import Any, Callable

from .event_base_module import BaseModule, make_module_entry
from .event_engine import ModuleEngine
from .event_event import EngineEvent, EventType


EVENT_TIMER = "eTimer"


@dataclass
class Event:
    type: str
    data: Any = None


class EventEngine:
    """
    Lightweight compatibility event engine used by vnpy.trader.
    """

    def __init__(self, interval: float = 1) -> None:
        """
        @brief 初始化事件队列、定时线程和处理函数映射。

        @param interval (float)
        """
        self._interval = interval
        self._queue: Queue[Event] = Queue()
        self._active = False
        self._thread = Thread(target=self._run, daemon=True)
        self._timer_thread = Thread(target=self._run_timer, daemon=True)
        self._handlers: dict[str, list[Callable[[Event], None]]] = defaultdict(list)
        self._general_handlers: list[Callable[[Event], None]] = []

    def start(self) -> None:
        """
        @brief 启动事件消费线程和定时线程。
        """
        if self._active:
            return

        self._active = True
        if not self._thread.is_alive():
            self._thread = Thread(target=self._run, daemon=True)
            self._thread.start()
        if not self._timer_thread.is_alive():
            self._timer_thread = Thread(target=self._run_timer, daemon=True)
            self._timer_thread.start()

    def stop(self) -> None:
        """
        @brief 停止事件线程并等待退出。
        """
        self._active = False
        self._thread.join(timeout=3)
        self._timer_thread.join(timeout=3)

    def put(self, event: Event) -> None:
        """
        @brief 将事件加入待处理队列。

        @param event (Event)
        """
        self._queue.put(event)

    def register(self, type: str, handler: Callable[[Event], None]) -> None:
        """
        @brief 为指定事件类型注册处理函数。

        @param type (str)
        @param handler (Callable[[Event], None])
        """
        handlers = self._handlers[type]
        if handler not in handlers:
            handlers.append(handler)

    def unregister(self, type: str, handler: Callable[[Event], None]) -> None:
        """
        @brief 移除指定事件类型的处理函数。

        @param type (str)
        @param handler (Callable[[Event], None])
        """
        handlers = self._handlers[type]
        if handler in handlers:
            handlers.remove(handler)

        if not handlers:
            self._handlers.pop(type, None)

    def register_general(self, handler: Callable[[Event], None]) -> None:
        """
        @brief 注册接收所有类型事件的处理函数。

        @param handler (Callable[[Event], None])
        """
        if handler not in self._general_handlers:
            self._general_handlers.append(handler)

    def unregister_general(self, handler: Callable[[Event], None]) -> None:
        """
        @brief 注销接收所有类型事件的处理函数。

        @param handler (Callable[[Event], None])
        """
        if handler in self._general_handlers:
            self._general_handlers.remove(handler)

    def _run(self) -> None:
        """
        @brief 持续从队列获取事件并交给处理函数。
        """
        while self._active:
            try:
                event = self._queue.get(timeout=1)
                self._process(event)
            except Empty:
                continue

    def _process(self, event: Event) -> None:
        """
        @brief 依次调用类型专用和通用事件处理函数。

        @param event (Event)
        """
        for handler in self._handlers.get(event.type, []):
            handler(event)

        for handler in self._general_handlers:
            handler(event)

    def _run_timer(self) -> None:
        """
        @brief 按配置的时间间隔发布定时事件。
        """
        while self._active:
            sleep(self._interval)
            self.put(Event(EVENT_TIMER))


__all__ = [
    "EVENT_TIMER",
    "BaseModule",
    "EngineEvent",
    "Event",
    "EventEngine",
    "EventType",
    "ModuleEngine",
    "make_module_entry",
]
