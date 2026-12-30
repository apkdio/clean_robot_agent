"""LLM 客户端与单轮调用的底层契约 DTO。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CallSpec:
    """单轮模型调用契约：标识归属阶段、系统提示词与可选的单次推理配置。"""

    stage: str = ""
    system: str = ""
    reasoning: dict | None = None


@dataclass
class ProviderConfig:
    """LLM 客户端配置：只负责连接与单次调用默认参数，不掺入 Stage 业务配置。"""

    provider: str = ""
    base_url: str = ""
    api_key_env: str = ""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_ms: int = 30000

    @classmethod
    def from_dict(cls, data: dict | None, *,
                  strict: bool = False) -> "ProviderConfig":
        data = data or {}
        if strict:
            for key in ("provider", "base_url", "api_key_env", "model",
                        "temperature", "max_tokens", "timeout_ms"):
                if key not in data or data[key] in (None, ""):
                    raise ValueError("config/agent.yaml 缺少 loop.%s" % key)
        return cls(
            provider=str(data.get("provider") or ""),
            base_url=str(data.get("base_url") or ""),
            api_key_env=str(data.get("api_key_env") or ""),
            model=str(data.get("model") or ""),
            temperature=float(data["temperature"] if data.get("temperature") is not None
                              else cls.temperature),
            max_tokens=int(data["max_tokens"] if data.get("max_tokens") is not None
                           else cls.max_tokens),
            timeout_ms=int(data["timeout_ms"] if data.get("timeout_ms") is not None
                           else cls.timeout_ms),
        )


@dataclass
class LLMResponse:
    text: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    model: str = ""
    raw: Any = None
    reasoning: str = ""


@dataclass
class LoopOutcome:
    ok: bool = True
    text: str = ""
    stop_reason: str | None = None
    model: str = ""
    provider: str = "loop"
    ms: int = 0
    degraded: bool = False
    error: str | None = None
    usage: dict = field(default_factory=dict)
    llm_calls: list[dict] = field(default_factory=list)
    aborted: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "text": self.text,
            "stop_reason": self.stop_reason,
            "model": self.model,
            "provider": self.provider,
            "ms": self.ms,
            "degraded": self.degraded,
            "error": self.error,
            "usage": self.usage,
            "llm_calls": self.llm_calls,
            "aborted": self.aborted,
        }


def now_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
