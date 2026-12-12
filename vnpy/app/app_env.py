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
        source = {key: self._freeze(value) for key, value in values.items()}
        object.__setattr__(self, "_values", MappingProxyType(source))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("runtime settings are read-only")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("runtime settings are read-only")

    @staticmethod
    def _freeze(value: object) -> ConfigValue:
        if isinstance(value, dict):
            return ConfigSection(value)
        if isinstance(value, list):
            return tuple(ConfigSection._freeze(item) for item in value)
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError(f"unsupported configuration value: {type(value).__name__}")

    def __getitem__(self, key: str) -> ConfigValue:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getattr__(self, name: str) -> ConfigValue:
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
        self._lock = Lock()
        self._run: _ActiveRun | None = None

    @contextmanager
    def activate(self, config: RuntimeConfig) -> Iterator[None]:
        """Publish configuration for the run and clear it on early exit or failure."""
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
        with self._lock:
            if self._run is None:
                raise RuntimeError("application environment is not active")
            return self._run

    @property
    def config(self) -> RuntimeConfig:
        """Validated runtime configuration, including typed market and split settings."""
        return self._current_run().config

    @property
    def settings(self) -> ConfigSection:
        """All fields from the configuration file, including disabled sections."""
        return self._current_run().settings


env = RuntimeEnvironment()
