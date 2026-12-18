"""Process-wide access to the configuration of the running application."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType
from typing import TypeAlias

from vnpy.config.config_runtime_config import RuntimeConfig


ConfigValue: TypeAlias = "ConfigSection | tuple[ConfigValue, ...] | str | int | float | bool | None"


class ConfigSection(Mapping[str, ConfigValue]):
    """Read-only JSON values with attribute access for configuration fields."""

    __slots__ = ("_values",)
    _values: Mapping[str, ConfigValue]

    def __init__(self, values: Mapping[str, object]) -> None:
        """
        @brief 将配置映射冻结为只读配置分组。

        @param values (Mapping[str, object])
        """
        source = {key: self._freeze(value) for key, value in values.items()}
        object.__setattr__(self, "_values", MappingProxyType(source))

    def __setattr__(self, name: str, value: object) -> None:
        """
        @brief 拦截对只读配置分组的属性赋值。

        @param name (str)
        @param value (object)
        """
        raise AttributeError("runtime settings are read-only")

    def __delattr__(self, name: str) -> None:
        """
        @brief 拦截对只读配置分组的属性删除。

        @param name (str)
        """
        raise AttributeError("runtime settings are read-only")

    @staticmethod
    def _freeze(value: object) -> ConfigValue:
        """
        @brief 递归冻结嵌套配置和序列。

        @param value (object)
        """
        if isinstance(value, dict):
            return ConfigSection(value)
        if isinstance(value, list):
            return tuple(ConfigSection._freeze(item) for item in value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"unsupported configuration value: {type(value).__name__}")

    def __getitem__(self, key: str) -> ConfigValue:
        """
        @brief 按键读取配置项。

        @param key (str)
        """
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        """
        @brief 迭代当前配置分组的所有键。
        """
        return iter(self._values)

    def __len__(self) -> int:
        """
        @brief 返回当前配置分组的键数量。
        """
        return len(self._values)

    def __getattr__(self, name: str) -> ConfigValue:
        """
        @brief 使用属性名访问配置项。

        @param name (str)
        """
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


@dataclass(frozen=True)
class _ActiveRun:
    config: RuntimeConfig
    settings: ConfigSection


class RuntimeEnvironment:
    """Expose one active application run to the main thread and its workers."""

    def __init__(self) -> None:
        """
        @brief 初始化保存应用与当前配置的上下文。
        """
        self._lock = Lock()
        self._run: _ActiveRun | None = None

    @contextmanager
    def activate(self, config: RuntimeConfig) -> Iterator[None]:
        """
        @brief Publish configuration for the run and clear it on early exit or failure.

        @param config (RuntimeConfig)
        """
        run = _ActiveRun(config.prepared(), ConfigSection(config.raw))
        with self._lock:
            if self._run is not None:
                raise RuntimeError("application environment is already active")
            self._run = run
        try:
            yield
        finally:
            with self._lock:
                self._run = None

    def _current_run(self) -> _ActiveRun:
        """
        @brief 读取当前运行上下文中的应用配置。
        """
        with self._lock:
            if self._run is None:
                raise RuntimeError("application environment is not active")
            return self._run

    @property
    def config(self) -> RuntimeConfig:
        """
        @brief Validated runtime configuration, including typed market and split settings.
        """
        return self._current_run().config

    @property
    def settings(self) -> ConfigSection:
        """
        @brief All fields from the configuration file, including disabled sections.
        """
        return self._current_run().settings


env = RuntimeEnvironment()
