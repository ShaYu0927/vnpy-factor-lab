"""
@brief 调用兼容 Chat Completions 的模型服务。
"""

import asyncio
import json
import os
from urllib.request import Request, urlopen

from .llm_config import LlmConfig


class ChatClient:
    def __init__(
        self, base_url: str, model: str, *, api_key: str | None = None,
        timeout_seconds: float = 30,
    ) -> None:
        """
        @brief 保存模型服务地址和认证信息。

        @param base_url (str) API 根地址，例如以 /v1 结尾的地址。
        @param model (str) 服务端模型名称。
        @param api_key (str | None) 可选的 Bearer 密钥。
        @param timeout_seconds (float) HTTP 超时秒数。
        @return None。
        """
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    @classmethod
    def from_config(cls, config: LlmConfig) -> "ChatClient":
        """
        @brief 根据独立配置创建客户端，并从环境变量读取认证密钥。

        @param config (LlmConfig) 已加载的 LLM 配置。
        @return 配置完成的模型客户端。
        @throws ValueError 指定的密钥环境变量为空。
        """
        api_key = os.environ.get(config.api_key_env) if config.api_key_env else None
        if config.api_key_env and not (api_key and api_key.strip()):
            raise ValueError(f"missing API key in {config.api_key_env}")
        return cls(config.base_url, config.model, api_key=api_key,
                   timeout_seconds=config.timeout_seconds)

    async def complete(self, system: str, prompt: str) -> str:
        """
        @brief 在工作线程提交 HTTP 请求，异步等待模型返回 JSON 文本。

        @param system (str) 系统提示词。
        @param prompt (str) 用户提示词。
        @return 模型生成的文本。
        """
        return await asyncio.to_thread(self._complete, system, prompt)

    def _complete(self, system: str, prompt: str) -> str:
        """
        @brief 执行阻塞式 HTTP 请求并解析模型回复。

        @param system (str) 系统提示词。
        @param prompt (str) 用户提示词。
        @return 模型生成的文本。
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        request = Request(self.endpoint, json.dumps(payload).encode("utf-8"), headers)
        with urlopen(request, timeout=self.timeout_seconds) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("model did not return text")
        return content
