"""MVP 的 mock LLM 会话：按脚本返回文本，或固定返回一个合法 MainDecision JSON。"""
from __future__ import annotations

import json
from typing import Any, Callable

from provider.types import LLMResponse


def _extract_query(messages: list[dict] | None) -> str:
    for message in reversed(messages or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        text = str(message.get("content") or "").strip()
        if "原始 query：" in text:
            line = text.split("原始 query：", 1)[1].splitlines()[0].strip()
            if line:
                return line
        return text[:100]
    return ""


class MockLLMClient:
    """实现 transport.complete 的 mock 会话；每个实例记录自己的调用历史。"""

    is_mock = True

    def __init__(self, responses: list[Any] | None = None,
                 responder: Callable[[list, dict], Any] | None = None,
                 model: str = "mock-model",
                 usage: dict | None = None):
        self._responses = list(responses or [])
        self._responder = responder or self._default_responder
        self.model_name = model
        self.usage = dict(usage or {"prompt_tokens": 10, "completion_tokens": 12,
                                    "total_tokens": 22})
        self.calls: list[dict] = []

    def complete(self, messages: list[dict], **kwargs) -> LLMResponse:
        self.calls.append({"messages": [dict(m) for m in messages], **kwargs})
        if self._responses:
            item = self._responses.pop(0)
        else:
            item = self._responder(messages, kwargs)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        return LLMResponse(
            text=str(item), model=kwargs.get("model") or self.model_name,
            usage=dict(self.usage),
        )

    @staticmethod
    def _default_responder(messages: list[dict], _kwargs: dict) -> str:
        query = _extract_query(messages)
        decision = {
            "schema_version": 1,
            "domain": "chitchat",
            "safety": {"level": "none", "labels": []},
            "rewrite": {"text": query, "changed": False},
            "ops": None,
            "answer": {
                "text": "模拟主决策回答：收到「%s」。" % query,
                "citations": [],
            },
            "emotion": "good",
            "confidence": {"domain": 0.9, "safety": 0.9, "ops": None},
            "reason": {
                "domain": "chitchat", "safety": "no_danger_signal",
                "rewrite": "none", "ops": "none",
                "emotion": "no_negative_signal",
            },
        }
        return json.dumps(decision, ensure_ascii=False)


def build_mock_provider(responses: list[Any] | None = None, **kwargs):
    """构造走 mock LLM 会话的 LoopProvider，供 MVP 与测试使用。"""
    from provider.loop_provider import LoopProvider

    return LoopProvider(
        transport=MockLLMClient(responses=responses, **kwargs),
        config={
            "provider": "mock",
            "model": kwargs.get("model") or "mock-model",
            "temperature": 0.0,
            "max_tokens": 2048,
            "timeout_ms": 30000,
        },
    )
