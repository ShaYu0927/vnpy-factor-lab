"""
@brief 加载独立的 LLM 与金融知识库配置。
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class LlmConfig:
    """
    @brief 定义模型连接参数和本地金融知识库路径。
    """

    base_url: str
    model: str
    api_key_env: str | None
    timeout_seconds: float
    knowledge_path: Path


def load_llm_config(path: str | Path) -> LlmConfig:
    """
    @brief 读取并校验 JSON 配置，将知识库相对路径解析到配置文件目录。

    @param path (str | Path) LLM 配置文件路径。
    @return 校验后的 LlmConfig。
    """
    source = Path(path).expanduser().resolve()
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != set(LlmConfig.__dataclass_fields__):
        raise ValueError("invalid LLM configuration fields")

    for name in ("base_url", "model", "knowledge_path"):
        if not isinstance(data[name], str) or not data[name].strip():
            raise ValueError(f"{name} must be a nonempty string")

    base_url = data["base_url"].strip().rstrip("/")
    url = urlsplit(base_url)
    if (url.scheme not in ("http", "https") or not url.hostname
            or url.username is not None or url.query or url.fragment):
        raise ValueError("base_url must be an HTTP(S) API root")
    api_key_env = data["api_key_env"]
    if api_key_env is not None and (
        not isinstance(api_key_env, str) or not api_key_env.strip()
        or "=" in api_key_env or "\x00" in api_key_env
    ):
        raise ValueError("api_key_env must be an environment variable name or null")
    timeout = data["timeout_seconds"]
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout_seconds must be positive and finite")

    knowledge_path = Path(data["knowledge_path"].strip()).expanduser()
    return LlmConfig(
        base_url, data["model"].strip(),
        api_key_env.strip() if api_key_env is not None else None,
        float(timeout), (source.parent / knowledge_path).resolve(),
    )
