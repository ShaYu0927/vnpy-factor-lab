from abc import ABC, abstractmethod
from typing import Any, Callable, TypeVar

from .event_context import ModuleContext
from .event_event import EngineEvent, EventType


ModuleT = TypeVar("ModuleT", bound="BaseModule")
ModuleEntry = Callable[[ModuleContext, EngineEvent], None]


class BaseModule(ABC):
    """
    Base class for business modules managed by ModuleEngine.

    ModuleEngine still works with entry functions. This class gives each module
    a stable object shape for config, state, object storage and event posting.
    """

    def __init__(self, ctx: ModuleContext) -> None:
        """
        @brief 保存模块运行上下文和事件投递器。

        @param ctx (ModuleContext)
        """
        self.ctx = ctx

    @abstractmethod
    def handle(self, event: EngineEvent) -> None:
        """
        @brief Handle one event from this module's queue.

        @param event (EngineEvent)
        """

    @property
    def name(self) -> str:
        """
        @brief 返回此模块的注册名称。
        """
        return self.ctx.module_name

    def get_config(self, key: str, default: Any = None) -> Any:
        """
        @brief 读取模块配置中的指定项。

        @param key (str)
        @param default (Any)
        """
        return self.ctx.get_config(key, default)

    def set_state(self, key: str, value: Any) -> None:
        """
        @brief 设置模块的运行状态项。

        @param key (str)
        @param value (Any)
        """
        self.ctx.set_state(key, value)

    def get_state(self, key: str, default: Any = None) -> Any:
        """
        @brief 读取模块的一个运行状态项。

        @param key (str)
        @param default (Any)
        """
        return self.ctx.get_state(key, default)

    def set_object(self, key: str, value: Any) -> None:
        """
        @brief 将对象保存到模块上下文。

        @param key (str)
        @param value (Any)
        """
        self.ctx.set_object(key, value)

    def get_object(self, key: str, default: Any = None) -> Any:
        """
        @brief 从模块上下文获取指定对象。

        @param key (str)
        @param default (Any)
        """
        return self.ctx.get_object(key, default)

    def post(
        self,
        target: str,
        event_type: EventType,
        data: dict[str, Any],
        symbol: str | None = None,
    ) -> bool:
        """
        @brief 通过引擎向目标模块投递事件。

        @param target (str)
        @param event_type (EventType)
        @param data (dict[str, Any])
        @param symbol (str | None)
        """
        return self.ctx.engine.post_event(
            target=target,
            event=EngineEvent(
                event_type=event_type,
                source=self.name,
                symbol=symbol,
                data=data,
            ),
        )


def get_module_instance(ctx: ModuleContext, module_class: type[ModuleT]) -> ModuleT:
    """
    @brief 从模块上下文获取对应的模块实例。

    @param ctx (ModuleContext)
    @param module_class (type[ModuleT])
    """
    key = f"_module_instance:{module_class.__name__}"
    instance = ctx.get_object(key)
    if instance is None:
        instance = module_class(ctx)
        ctx.set_object(key, instance)
    return instance


def make_module_entry(module_class: type[ModuleT]) -> ModuleEntry:
    """
    @brief 将模块类包装成模块引擎可以启动的入口。

    @param module_class (type[ModuleT])
    """
    def entry(ctx: ModuleContext, event: EngineEvent) -> None:
        """
        @brief 构建模块实例并将事件交给模块处理。

        @param ctx (ModuleContext)
        @param event (EngineEvent)
        """
        module = get_module_instance(ctx, module_class)
        module.handle(event)

    return entry
