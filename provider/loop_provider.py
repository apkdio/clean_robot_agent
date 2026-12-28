"""唯一模型会话 Provider：单轮纯调用，校验与多轮编排由 Stage 负责。"""
from __future__ import annotations

import copy
import json
import re
import time
from typing import Any, Callable

from common.config import get_loop_config
from common.llm_log import write_llm_exchange
from common.logging import get_logger
from provider.messages import normalize_messages, system_message
from provider.transport import OpenRouterTransport, ProviderError
from provider.types import (
    LLMResponse,
    LoopContext,
    LoopOutcome,
    LoopSpec,
    ProviderConfig,
    now_ms,
)
from provider.validation import validate_schema

logger = get_logger("provider.loop")

def _tag_messages_with_stage(messages: list, stage: str) -> list:
    """日志用消息副本：在 role 后插入 loop_stage，不影响实际发给模型的消息。"""
    tagged = []
    for message in messages or []:
        if not isinstance(message, dict):
            tagged.append(message)
            continue
        row = {}
        for key, value in message.items():
            if key == "loop_stage":
                continue
            row[key] = value
            if key == "role":
                row["loop_stage"] = stage
        if "loop_stage" not in row:
            row["loop_stage"] = stage
        tagged.append(row)
    return tagged


def _remove_trailing_commas(text: str) -> str:
    """去掉 JSON 中对象/数组末尾的逗号（忽略字符串内部）。"""
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    while i < len(text):
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _scan_json_objects_all(text: str) -> list[tuple[int, int, dict]]:
    decoder = json.JSONDecoder()
    items: list[tuple[int, int, dict]] = []
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, end = decoder.raw_decode(text[start:])
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            items.append((int(end), start, obj))
    return items


def _scan_json_objects(text: str) -> dict | None:
    best = None  # (end, start, obj)
    for candidate in _scan_json_objects_all(text):
        end, start, _obj = candidate
        # 无 schema 时保持原行为：优先取覆盖范围最大的对象；同跨度取更靠后的。
        if best is None or end > best[0] or (end == best[0] and start >= best[1]):
            best = candidate
    return best[2] if best else None


def _pick_by_schema(candidates: list[dict], schema: dict | None) -> dict | None:
    if not schema:
        return None
    for obj in reversed(candidates):
        if not validate_schema(obj, schema):
            return obj
    return None


def parse_json_object(text: str, schema: dict | None = None) -> dict | None:
    """从模型输出中稳健提取 JSON 对象。

    支持纯 JSON、Markdown 代码块、前后解释文本、多个对象以及对象尾逗号；
    传入 schema 时优先返回最后一个满足 schema 的候选对象；解析失败返回 None。
    """
    if not isinstance(text, str):
        return None
    cleaned = text.strip().lstrip("\ufeff")
    if not cleaned:
        return None
    if not schema:
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass

    candidates: list[dict] = []

    def add_text(block_text: str):
        block = block_text.strip()
        if not block:
            return
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                candidates.append(obj)
                return
        except (ValueError, TypeError):
            pass
        for end, start, obj in sorted(
                _scan_json_objects_all(block), key=lambda item: item[1]):
            candidates.append(obj)

    if schema:
        add_text(cleaned)
        fenced = re.findall(r"```(?:json)?\s*(.*?)```", cleaned,
                            flags=re.IGNORECASE | re.DOTALL)
        for block in fenced:
            add_text(block)
        fixed = _remove_trailing_commas(cleaned)
        if fixed != cleaned:
            add_text(fixed)
        picked = _pick_by_schema(candidates, schema)
        if picked is not None:
            return picked
        # 没有满足 schema 的候选时仍返回一个 JSON 对象，交给 Stage 报告 invalid_schema。

    fenced = re.findall(r"```(?:json)?\s*(.*?)```", cleaned,
                        flags=re.IGNORECASE | re.DOTALL)
    for block in fenced:
        block = block.strip()
        if not block:
            continue
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            obj = _scan_json_objects(block)
            if obj is not None:
                return obj

    obj = _scan_json_objects(cleaned)
    if obj is not None:
        return obj
    fixed = _remove_trailing_commas(cleaned)
    if fixed != cleaned:
        try:
            obj = json.loads(fixed)
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass
        obj = _scan_json_objects(fixed)
        if obj is not None:
            return obj
    return None


def _prepare_messages(spec: LoopSpec, messages: list[dict] | None) -> list[dict]:
    out = normalize_messages(messages)
    if spec.system and not any(m.get("role") == "system" for m in out):
        out.insert(0, system_message(spec.system))
    return out


def _sum_usage(total: dict, item: dict) -> None:
    for key in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        val = (item or {}).get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            total[key] = int(total.get(key, 0)) + int(val)


class LoopProvider:
    """无跨轮状态的单轮模型调用器；多轮编排与校验由 Stage 负责。"""

    provider_name = "loop"

    def __init__(self, *, transport: Any = None, config: dict | None = None,
                 trace_sink: Any = None):
        self.config = ProviderConfig.from_dict(config if config is not None else get_loop_config())
        self.transport = transport or OpenRouterTransport(
            api_key_env=self.config.api_key_env,
            base_url=self.config.base_url,
            model=self.config.model,
        )
        self.trace_sink = trace_sink

    # ---- public ----

    def run(self, spec: LoopSpec, messages: list[dict] | None = None, *,
            loop_context: LoopContext | None = None,
            stop_check: Callable[[], bool] | None = None) -> LoopOutcome:
        started = time.perf_counter()
        model = spec.model or self.config.model
        prepared = _prepare_messages(spec, messages)
        self._sync_context(loop_context, spec, model)
        if stop_check is not None and stop_check():
            return self._finish(
                started, spec, model,
                ok=False, aborted=True, stop_reason="aborted",
            )
        return self._run_single(started, spec, model, prepared, loop_context,
                                stop_check=stop_check)

    # ---- single turn ----

    def _run_single(self, started: float, spec: LoopSpec, model: str,
                    messages: list[dict], loop_context: LoopContext | None,
                    *, stop_check: Callable[[], bool] | None) -> LoopOutcome:
        """单轮纯客户端调用：不解析、不校验、不重试，校验由 Stage 负责。"""
        calls: list[dict] = []
        usage: dict = {}
        if stop_check is not None and stop_check():
            return self._finish(started, spec, model,
                                calls=calls, usage=usage,
                                ok=False, aborted=True, stop_reason="aborted")
        call_started = time.perf_counter()
        try:
            resp = self._complete(spec, model, messages,
                                  loop_context=loop_context)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "provider_error")
            self._call_record(calls, spec, model, status="error",
                              ms=now_ms(call_started), error=code)
            return self._finish(started, spec, model,
                                calls=calls, usage=usage,
                                ok=False, error=code, degraded=True)
        _sum_usage(usage, resp.usage)
        if stop_check is not None and stop_check():
            self._call_record(calls, spec, model, status="aborted",
                              ms=now_ms(call_started), usage=resp.usage)
            return self._finish(started, spec, model,
                                calls=calls, usage=usage,
                                ok=False, aborted=True, stop_reason="aborted")
        if not (resp.text or "").strip():
            self._call_record(calls, spec, model, status="error",
                              ms=now_ms(call_started), usage=resp.usage,
                              error="empty_response")
            return self._finish(started, spec, model,
                                calls=calls, usage=usage,
                                ok=False, error="empty_response", degraded=True)
        self._call_record(calls, spec, model, status="ok",
                          ms=now_ms(call_started), usage=resp.usage)
        return self._finish(started, spec, model,
                            calls=calls, usage=usage,
                            ok=True, text=resp.text or "", stop_reason="sufficient")

    # ---- helpers ----

    def _complete(self, spec: LoopSpec, model: str, messages: list[dict],
                  *, loop_context: LoopContext | None = None) -> LLMResponse:
        params = {
            "temperature": (spec.temperature if spec.temperature is not None
                            else self.config.temperature),
            "max_tokens": (spec.max_tokens if spec.max_tokens is not None
                           else self.config.max_tokens),
            "timeout_ms": (spec.timeout_ms if spec.timeout_ms is not None
                           else self.config.timeout_ms),
            "response_format": spec.response_format,
        }
        request_snapshot = copy.deepcopy(messages)
        started = time.perf_counter()
        try:
            resp = self.transport.complete(messages, model=model, **params)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "provider_error")
            self._log_raw_exchange(
                spec, model, loop_context, request_snapshot, params,
                None, code, now_ms(started))
            raise
        self._log_raw_exchange(
            spec, model, loop_context, request_snapshot, params,
            {
                "text": resp.text or "",
                "reasoning": getattr(resp, "reasoning", "") or "",
                "finish_reason": resp.finish_reason,
                "usage": resp.usage,
                "tool_calls": resp.tool_calls,
            }, None, now_ms(started))
        return resp

    def _log_raw_exchange(self, spec: LoopSpec, model: str,
                          loop_context: LoopContext | None,
                          messages: list, params: dict,
                          response: Any, error: str | None, ms: int) -> None:
        stage = spec.stage or "unknown"
        write_llm_exchange({
            "session_id": (getattr(loop_context, "session_id", "")
                           if loop_context is not None else ""),
            "turn_index": (getattr(loop_context, "turn_index", None)
                           if loop_context is not None else None),
            "loop_id": (getattr(loop_context, "loop_id", "")
                        if loop_context is not None else ""),
            "stage": stage,
            "model": model,
            "request": {
                "messages": _tag_messages_with_stage(messages, stage),
                "params": params,
                "tools": [],
            },
            "response": response,
            "error": error,
            "ms": int(ms),
        }, transport=self.transport)

    def _call_record(self, calls: list[dict], spec: LoopSpec, model: str, *,
                     status: str, ms: int, usage: dict | None = None,
                     error: str | None = None) -> None:
        record = {
            "call": len(calls) + 1,
            "stage": spec.stage or "unknown",
            "provider": self.provider_name,
            "model": model,
            "status": status,
            "ms": int(ms),
            "degraded": status in ("error", "aborted"),
            "max_turns": (spec.max_turns if spec.max_turns is not None
                          else self.config.max_turns),
            "tools": [],
        }
        if usage:
            record["usage"] = {k: int(v) for k, v in usage.items()
                               if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if error:
            record["error"] = error
        calls.append(record)
        self._emit("llm_call", record)

    def _finish(self, started: float, spec: LoopSpec, model: str, *,
                calls: list[dict] | None = None, usage: dict | None = None,
                ok: bool = True, text: str = "", stop_reason: str | None = None,
                degraded: bool = False, error: str | None = None,
                aborted: bool = False) -> LoopOutcome:
        return LoopOutcome(
            ok=ok, text=text, stop_reason=stop_reason,
            model=model, provider=self.provider_name, ms=now_ms(started),
            degraded=degraded, error=error, usage=usage or {},
            llm_calls=calls or [], aborted=aborted,
        )

    def _sync_context(self, loop_context: LoopContext | None, spec: LoopSpec,
                      model: str) -> None:
        if loop_context is None:
            return
        loop_context.stage = spec.stage or "unknown"
        loop_context.max_observation_chars = (
            spec.max_observation_chars
            if spec.max_observation_chars is not None
            else self.config.max_observation_chars
        )
        loop_context.budgets.update({
            "max_turns": spec.max_turns if spec.max_turns is not None else self.config.max_turns,
            "max_search_turns": (spec.max_search_turns if spec.max_search_turns is not None
                                 else self.config.max_search_turns),
            "max_tool_calls": (spec.max_tool_calls if spec.max_tool_calls is not None
                               else self.config.max_tool_calls),
            "model": model,
        })

    def _emit(self, event: str, payload: Any) -> None:
        sink = self.trace_sink
        if sink is None:
            return
        for name in ("on_" + event, "record_" + event):
            fn = getattr(sink, name, None)
            if callable(fn):
                try:
                    fn(payload)
                except Exception:  # noqa: BLE001
                    pass
                return
