from __future__ import annotations

import pickle
from pathlib import Path
from typing import TypeVar


SerializableT = TypeVar("SerializableT", bound="Serializable")


class Serializable:
    """Mixin for persisting standalone model objects with pickle."""

    def save(self, path: str | Path) -> None:
        """
        @brief 将可序列化的模型对象写入指定文件。

        @param path (str | Path)
        """
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls: type[SerializableT], path: str | Path) -> SerializableT:
        """
        @brief 从文件恢复序列化的模型对象。

        @param path (str | Path)
        """
        with Path(path).expanduser().resolve().open("rb") as file:
            value = pickle.load(file)
        if not isinstance(value, cls):
            raise TypeError(f"serialized object is not a {cls.__name__}")
        return value
