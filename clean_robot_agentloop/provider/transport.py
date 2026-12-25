"""OpenAI 兼容模型传输层；只负责发请求和取文本，不理解 loop 或业务。"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Iterator

from common.logging import get_logger
from provider.types import LLMResponse, StreamChunk

logger = get_logger("provider.transport")


class ProviderError(RuntimeError):
    """模型传输层可归类的错误。"""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


class ProviderConfigError(ProviderError):
    """缺少 key 或 endpoint 配置错误。"""


def _usage_of(obj: Any) -> dict:
    if obj is None:
        return {}
    data = obj.model_dump() if hasattr(obj, "model_dump") else {}
    out = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = data.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out[key] = int(val)
    details = data.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), (int, float)):
        out["reasoning_tokens"] = int(details["reasoning_tokens"])
    return out


def _normalize_base_url(base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
            else:
                text = getattr(item, "text", None)
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return str(content)


def _reasoning_of(message: Any) -> str:
    if message is None:
        return ""
    data = None
    if hasattr(message, "model_dump"):
        try:
            data = message.model_dump()
        except Exception:  # noqa: BLE001
            data = None
    if data is None and isinstance(message, dict):
        data = message
    if not isinstance(data, dict):
        data = {}
        for key in ("reasoning", "reasoning_content"):
            val = getattr(message, key, None)
            if isinstance(val, str) and val:
                return val
        return ""
    for key in ("reasoning", "reasoning_content"):
        val = data.get(key)
        if isinstance(val, str) and val:
            return val
    return ""


def _tool_calls_of(message: Any) -> list[dict]:
    calls = getattr(message, "tool_calls", None) or []
    out = []
    for call in calls:
        data = call.model_dump() if hasattr(call, "model_dump") else call
        if not isinstance(data, dict):
            continue
        fn = data.get("function") if isinstance(data.get("function"), dict) else {}
        args = fn.get("arguments")
        if not isinstance(args, str):
            args = json.dumps(args or {}, ensure_ascii=False)
        out.append({
            "id": str(data.get("id") or ""),
            "type": data.get("type") or "function",
            "function": {
                "name": str(fn.get("name") or ""),
                "arguments": args,
            },
        })
    return out


class OpenRouterTransport:
    """OpenRouter / OpenAI 兼容接口的薄传输实现。"""

    def __init__(self, *, api_key: str | None = None, base_url: str = "",
                 api_key_env: str = "", model: str = "",
                 client_factory: Callable | None = None,
                 max_retries: int | None = None,
                 retry_base_delay: float | None = None):
        self.api_key = api_key
        self.base_url = _normalize_base_url(base_url)
        self.api_key_env = str(api_key_env or "").strip()
        self.model = model
        self._client_factory = client_factory
        self._client_cache: dict[float, Any] = {}
        if max_retries is None:
            max_retries = int(os.environ.get("AGENTLOOP_PROVIDER_MAX_RETRIES", "2"))
        if retry_base_delay is None:
            retry_base_delay = float(os.environ.get("AGENTLOOP_PROVIDER_RETRY_DELAY", "1.0"))
        self.max_retries = max(0, int(max_retries))
        self.retry_base_delay = max(0.0, float(retry_base_delay))

    def _retryable(self, exc: BaseException) -> str | None:
        code = _classify_error(exc)
        if code in ("provider_rate_limit", "provider_timeout", "provider_network"):
            return code
        return None

    def _call_with_retry(self, fn, *, label: str):
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                code = self._retryable(exc)
                if code is None or attempt >= self.max_retries:
                    raise
                delay = self.retry_base_delay * (2 ** attempt)
                logger.warning("[Provider] %s %s, retry %d/%d after %.2fs",
                               label, code, attempt + 1, self.max_retries, delay)
                if delay > 0:
                    time.sleep(delay)
                attempt += 1

    def _resolve_api_key(self) -> str | None:
        if self.api_key:
            return self.api_key
        if not self.api_key_env:
            return None
        return os.environ.get(self.api_key_env)

    def _client(self, timeout_ms: int = 30000):
        if not self.base_url:
            raise ProviderConfigError(
                "missing_base_url",
                "未配置 loop.base_url（请在 config/agent.yaml 中配置）")
        if not self.api_key and not self.api_key_env:
            raise ProviderConfigError(
                "missing_api_key",
                "未配置 loop.api_key_env（请在 config/agent.yaml 中配置）")
        api_key = self._resolve_api_key()
        if not api_key:
            raise ProviderConfigError(
                "missing_api_key",
                "未设置环境变量 %s（或在项目根目录 .env 中配置）" % self.api_key_env)
        timeout_s = max(0.001, timeout_ms / 1000.0)
        cached = self._client_cache.get(timeout_s)
        if cached is not None:
            return cached
        if self._client_factory is not None:
            client = self._client_factory(api_key, self.base_url, timeout_s)
        else:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=timeout_s)
        self._client_cache[timeout_s] = client
        return client

    def complete(self, messages: list[dict], *, model: str = "",
                 temperature: float = 0.0, max_tokens: int = 2048,
                 timeout_ms: int = 30000,
                 response_format: dict | None = None,
                 tools: list[dict] | None = None) -> LLMResponse:
        model_name = model or self.model
        if not model_name:
            raise ProviderConfigError("missing_model")
        client = self._client(timeout_ms)
        kwargs = {
            "model": model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "timeout": max(0.001, timeout_ms / 1000.0),
        }
        if response_format:
            kwargs["response_format"] = response_format
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        started = time.perf_counter()
        try:
            resp = self._call_with_retry(
                lambda: client.chat.completions.create(**kwargs),
                label="complete")
        except Exception as exc:
            code = _classify_error(exc)
            if code == "provider_auth":
                key = self._resolve_api_key() or ""
                logger.warning(
                    "[Provider] auth rejected: env=%s key_len=%d "
                    "(check key value in this process/.env)",
                    self.api_key_env, len(key))
            logger.warning("[Provider] complete failed: %s", code)
            raise ProviderError(code) from exc
        choice = (getattr(resp, "choices", None) or [None])[0]
        message = getattr(choice, "message", None)
        text = _content_text(getattr(message, "content", None))
        finish_reason = getattr(choice, "finish_reason", None)
        usage = _usage_of(getattr(resp, "usage", None))
        tool_calls = _tool_calls_of(message)
        reasoning = _reasoning_of(message)
        logger.info("[Provider] complete model=%s ms=%d chars=%d tool_calls=%d",
                    model_name, int((time.perf_counter() - started) * 1000),
                    len(text), len(tool_calls))
        return LLMResponse(text=text, finish_reason=finish_reason, usage=usage,
                           model=model_name, tool_calls=tool_calls,
                           reasoning=reasoning)

    def stream(self, messages: list[dict], *, model: str = "",
               temperature: float = 0.0, max_tokens: int = 2048,
               timeout_ms: int = 30000,
               response_format: dict | None = None) -> Iterator[StreamChunk]:
        model_name = model or self.model
        if not model_name:
            raise ProviderConfigError("missing_model")
        client = self._client(timeout_ms)
        kwargs = {
            "model": model_name,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "timeout": max(0.001, timeout_ms / 1000.0),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if response_format:
            kwargs["response_format"] = response_format
        try:
            stream = self._call_with_retry(
                lambda: client.chat.completions.create(**kwargs),
                label="stream")
            for chunk in stream:
                choice = (getattr(chunk, "choices", None) or [None])[0]
                delta = getattr(choice, "delta", None) if choice else None
                text = _content_text(getattr(delta, "content", None)) if delta else ""
                finish = getattr(choice, "finish_reason", None) if choice else None
                usage = _usage_of(getattr(chunk, "usage", None))
                if text or finish or usage:
                    yield StreamChunk(text=text, finish_reason=finish,
                                      usage=usage, model=model_name)
        except Exception as exc:
            code = _classify_error(exc)
            if code == "provider_auth":
                key = self._resolve_api_key() or ""
                logger.warning(
                    "[Provider] auth rejected: env=%s key_len=%d "
                    "(check key value in this process/.env)",
                    self.api_key_env, len(key))
            logger.warning("[Provider] stream failed: %s", code)
            raise ProviderError(code) from exc


def _classify_error(exc: BaseException) -> str:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if isinstance(exc, ProviderError):
        return exc.code
    if isinstance(exc, TimeoutError) or "timeout" in name or "timeout" in text:
        return "provider_timeout"
    if "429" in text or "rate limit" in text or "ratelimit" in name or "rate_limit" in text:
        return "provider_rate_limit"
    if "auth" in name or "401" in text or "403" in text:
        return "provider_auth"
    if "connection" in name or "network" in name:
        return "provider_network"
    return "provider_error"
