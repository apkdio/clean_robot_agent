"""唯一模型会话 Provider：单轮决策、工具循环和流式生成。"""
from __future__ import annotations

import copy
import json
import re
import time
from typing import Any, Callable

from common.config import get_loop_config
from common.llm_log import write_llm_exchange
from common.logging import get_logger
from provider.messages import (
    assistant_message,
    normalize_messages,
    system_message,
    tool_call_arguments,
    tool_call_name,
    tool_message,
)
from provider.transport import OpenRouterTransport, ProviderError
from provider.types import (
    LoopContext,
    LoopOutcome,
    LoopStep,
    LLMResponse,
    LoopSpec,
    ProviderConfig,
    ToolResult,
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
    """无跨轮状态的 Loop 编排器；模型传输由 transport 注入。"""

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
            stop_check: Callable[[], bool] | None = None,
            on_chunk: Callable[[str], None] | None = None) -> LoopOutcome:
        started = time.perf_counter()
        model = spec.model or self.config.model
        prepared = _prepare_messages(spec, messages)
        self._sync_context(loop_context, spec, model)
        if stop_check is not None and stop_check():
            return self._finish(
                started, spec, model, loop_context,
                ok=False, aborted=True, stop_reason="aborted",
            )
        if spec.stream:
            return self._run_stream(started, spec, model, prepared, loop_context,
                                    stop_check=stop_check, on_chunk=on_chunk)
        if spec.tools:
            return self._run_tools(started, spec, model, prepared, loop_context,
                                   stop_check=stop_check)
        return self._run_single(started, spec, model, prepared, loop_context,
                                stop_check=stop_check)

    # ---- single turn ----

    def _run_single(self, started: float, spec: LoopSpec, model: str,
                    messages: list[dict], loop_context: LoopContext | None,
                    *, stop_check: Callable[[], bool] | None) -> LoopOutcome:
        """单轮纯客户端调用：不解析、不校验、不重试，校验由 Stage 负责。"""
        calls: list[dict] = []
        steps: list[LoopStep] = []
        usage: dict = {}
        if stop_check is not None and stop_check():
            return self._finish(started, spec, model, loop_context,
                                calls=calls, steps=steps, usage=usage,
                                ok=False, aborted=True, stop_reason="aborted")
        call_started = time.perf_counter()
        try:
            resp = self._complete(spec, model, messages,
                                  loop_context=loop_context)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "provider_error")
            self._call_record(calls, spec, model, status="error",
                              ms=now_ms(call_started), error=code,
                              loop_context=loop_context)
            return self._finish(started, spec, model, loop_context,
                                calls=calls, steps=steps, usage=usage,
                                ok=False, error=code, degraded=True)
        _sum_usage(usage, resp.usage)
        if stop_check is not None and stop_check():
            self._call_record(calls, spec, model, status="aborted",
                              ms=now_ms(call_started), usage=resp.usage,
                              loop_context=loop_context)
            return self._finish(started, spec, model, loop_context,
                                calls=calls, steps=steps, usage=usage,
                                ok=False, aborted=True, stop_reason="aborted")
        if not (resp.text or "").strip():
            self._call_record(calls, spec, model, status="error",
                              ms=now_ms(call_started), usage=resp.usage,
                              loop_context=loop_context, error="empty_response")
            return self._finish(started, spec, model, loop_context,
                                calls=calls, steps=steps, usage=usage,
                                ok=False, error="empty_response", degraded=True)
        self._call_record(calls, spec, model, status="ok",
                          ms=now_ms(call_started), usage=resp.usage,
                          loop_context=loop_context)
        return self._finish(started, spec, model, loop_context,
                            calls=calls, steps=steps, usage=usage,
                            ok=True, text=resp.text or "", stop_reason="sufficient",
                            validation={"ok": True, "state": None, "errors": []})

    # ---- tool loop ----

    def _run_tools(self, started: float, spec: LoopSpec, model: str,
                   messages: list[dict], loop_context: LoopContext | None,
                   *, stop_check: Callable[[], bool] | None) -> LoopOutcome:
        calls: list[dict] = []
        steps: list[LoopStep] = []
        usage: dict = {}
        tools = {t.name: t for t in spec.tools}
        max_turns = spec.max_turns if spec.max_turns is not None else (
            spec.max_search_turns if spec.max_search_turns is not None
            else self.config.max_search_turns)
        max_tool_calls = (spec.max_tool_calls if spec.max_tool_calls is not None
                          else self.config.max_tool_calls)
        retries = spec.invalid_retries if spec.invalid_retries is not None else self.config.invalid_retries
        max_obs = (spec.max_observation_chars if spec.max_observation_chars is not None
                   else self.config.max_observation_chars)
        tool_calls = 0
        invalid_left = retries
        last_obj: dict | None = None
        turn = 1
        while turn <= max_turns:
            if stop_check is not None and stop_check():
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=False, aborted=True, stop_reason="aborted")
            call_started = time.perf_counter()
            try:
                resp = self._complete(spec, model, messages,
                                      loop_context=loop_context)
            except Exception as exc:  # noqa: BLE001
                code = getattr(exc, "code", "provider_error")
                self._call_record(calls, spec, model, status="error",
                                  ms=now_ms(call_started), error=code,
                                  loop_context=loop_context)
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=False, error=code, degraded=True,
                                    stop_reason="tool_error")
            _sum_usage(usage, resp.usage)
            if stop_check is not None and stop_check():
                self._call_record(calls, spec, model, status="aborted",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=False, aborted=True,
                                    stop_reason="aborted")
            if resp.tool_calls:
                native = self._execute_native_tool_calls(
                    started, spec, model, resp, messages, tools, steps, calls,
                    usage, loop_context, call_started, max_obs, max_tool_calls,
                    tool_calls, turn, stop_check,
                )
                if native is not None:
                    return native
                tool_calls += len(resp.tool_calls)
                turn += 1
                invalid_left = retries
                continue
            obj = parse_json_object(resp.text)
            if not isinstance(obj, dict):
                self._call_record(calls, spec, model, status="invalid_json",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                if invalid_left > 0:
                    invalid_left -= 1
                    messages.append({"role": "assistant", "content": resp.text})
                    messages.append({"role": "user", "content":
                                     "只输出一个 JSON 对象，包含 action 和必要参数。"})
                    continue
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=False, error="invalid_json", degraded=True,
                                    stop_reason="tool_error",
                                    validation={"ok": False, "state": "invalid",
                                                "errors": ["invalid_json"]})
            last_obj = obj
            action = str(obj.get("action") or "").strip()
            if action in spec.finish_actions:
                self._add_step(steps, spec, action="finish",
                               reason=obj.get("reason"),
                               payload={k: v for k, v in obj.items()
                                        if k not in ("action", "reason")})
                self._call_record(calls, spec, model, status="ok",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=True, decision=obj,
                                    stop_reason=str(obj.get("stop_reason") or "sufficient"))
            if action in tools:
                tool = tools[action]
                args = self._tool_args(obj)
                arg_errors = validate_schema(args, tool.parameters) if tool.parameters else []
                if arg_errors:
                    if invalid_left > 0:
                        invalid_left -= 1
                        messages.append({"role": "assistant", "content": resp.text})
                        messages.append({"role": "user", "content":
                                         "工具参数不合法：%s" % ", ".join(arg_errors)})
                        continue
                    self._call_record(calls, spec, model, status="invalid_schema",
                                      ms=now_ms(call_started), usage=resp.usage,
                                      loop_context=loop_context)
                    return self._finish(started, spec, model, loop_context,
                                        calls=calls, steps=steps, usage=usage,
                                        ok=False, error="invalid_schema", degraded=True,
                                        stop_reason="tool_error",
                                        validation={"ok": False, "state": "invalid",
                                                    "errors": arg_errors})
                if stop_check is not None and stop_check():
                    self._call_record(calls, spec, model, status="aborted",
                                      ms=now_ms(call_started), usage=resp.usage,
                                      loop_context=loop_context)
                    return self._finish(started, spec, model, loop_context,
                                        calls=calls, steps=steps, usage=usage,
                                        ok=False, aborted=True,
                                        stop_reason="aborted")
                t0 = time.perf_counter()
                try:
                    result = tool.handler(args)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[Provider] tool %s failed: %s", action, type(exc).__name__)
                    self._call_record(calls, spec, model, status="ok",
                                      ms=now_ms(call_started), usage=resp.usage,
                                      loop_context=loop_context)
                    self._add_step(steps, spec, action=action,
                                   reason="tool_error", payload=args,
                                   ms=now_ms(t0))
                    return self._finish(started, spec, model, loop_context,
                                        calls=calls, steps=steps, usage=usage,
                                        ok=False, error="tool_error", degraded=True,
                                        stop_reason="tool_error")
                if isinstance(result, ToolResult):
                    observation = result.text or ""
                elif isinstance(result, str):
                    observation = result
                else:
                    observation = json.dumps(result, ensure_ascii=False, default=str)
                observation = observation[:max(0, max_obs)]
                self._add_step(steps, spec, action=action,
                               reason=obj.get("reason") or "tool_call", payload=args,
                               observation=observation, ms=now_ms(t0))
                self._call_record(calls, spec, model, status="ok",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                tool_calls += 1
                if tool.counts_as_search and loop_context is not None:
                    loop_context.search_turns += 1
                messages.append({"role": "assistant", "content": resp.text})
                messages.append({"role": "user", "content": "观察结果：\n%s" % observation})
                invalid_left = retries
                turn += 1
                if max_tool_calls and tool_calls >= max_tool_calls:
                    return self._finish(started, spec, model, loop_context,
                                        calls=calls, steps=steps, usage=usage,
                                        ok=True, decision=last_obj,
                                        stop_reason="max_turns")
                continue
            # 没有 action 的 JSON 视为最终决策；未知 action 才视为非法输出。
            if not action:
                self._call_record(calls, spec, model, status="ok",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                return self._finish(started, spec, model, loop_context,
                                    calls=calls, steps=steps, usage=usage,
                                    ok=True, decision=obj,
                                    stop_reason=str(obj.get("stop_reason") or "sufficient"))
            if invalid_left > 0:
                invalid_left -= 1
                messages.append({"role": "assistant", "content": resp.text})
                messages.append({"role": "user", "content":
                                 "未知 action：%s。只能使用可用工具或 finish。" % action})
                continue
            self._call_record(calls, spec, model, status="invalid_action",
                              ms=now_ms(call_started), usage=resp.usage,
                              loop_context=loop_context)
            return self._finish(started, spec, model, loop_context,
                                calls=calls, steps=steps, usage=usage,
                                ok=False, error="unknown_action", degraded=True,
                                stop_reason="tool_error",
                                validation={"ok": False, "state": "invalid",
                                            "errors": ["unknown_action"]})
        return self._finish(started, spec, model, loop_context,
                            calls=calls, steps=steps, usage=usage,
                            ok=True, decision=last_obj, stop_reason="max_turns")

    @staticmethod
    def _tool_args(obj: dict) -> dict:
        args = obj.get("args")
        if args is None:
            return {k: v for k, v in obj.items() if k not in ("action", "reason")}
        return args if isinstance(args, dict) else {}

    def _execute_native_tool_calls(self, started, spec, model, resp, messages,
                                   tools, steps, calls, usage, loop_context,
                                   call_started, max_obs, max_tool_calls,
                                   tool_calls_before, turn, stop_check=None):
        """处理 OpenAI 原生 tool_calls；返回非 None 表示本轮已终止。"""
        normalized_calls = []
        for index, call in enumerate(resp.tool_calls, 1):
            call_id = str(call.get("id") or "").strip() or "call_%d_%d" % (turn, index)
            normalized_calls.append({
                "id": call_id,
                "type": call.get("type") or "function",
                "function": {
                    "name": tool_call_name(call),
                    "arguments": tool_call_arguments(call),
                },
            })
        messages.append(assistant_message(resp.text, normalized_calls))
        self._call_record(calls, spec, model, status="ok",
                          ms=now_ms(call_started), usage=resp.usage,
                          loop_context=loop_context)
        tool_calls = tool_calls_before
        for call in normalized_calls:
            action = call["function"]["name"]
            if action not in tools:
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=False, error="unknown_action", degraded=True,
                    stop_reason="tool_error",
                    validation={"ok": False, "state": "invalid",
                                "errors": ["unknown_action"]})
            tool = tools[action]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except (ValueError, TypeError):
                args = None
            if not isinstance(args, dict):
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=False, error="invalid_args", degraded=True,
                    stop_reason="tool_error",
                    validation={"ok": False, "state": "invalid",
                                "errors": ["invalid_args"]})
            arg_errors = validate_schema(args, tool.parameters) if tool.parameters else []
            if arg_errors:
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=False, error="invalid_schema", degraded=True,
                    stop_reason="tool_error",
                    validation={"ok": False, "state": "invalid",
                                "errors": arg_errors})
            if stop_check is not None and stop_check():
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=False, aborted=True, stop_reason="aborted")
            t0 = time.perf_counter()
            try:
                result = tool.handler(args)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[Provider] tool %s failed: %s", action, type(exc).__name__)
                self._add_step(steps, spec, action=action, reason="tool_error",
                               payload=args, ms=now_ms(t0))
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=False, error="tool_error", degraded=True,
                    stop_reason="tool_error")
            if isinstance(result, ToolResult):
                observation = result.text or ""
            elif isinstance(result, str):
                observation = result
            else:
                observation = json.dumps(result, ensure_ascii=False, default=str)
            observation = observation[:max(0, max_obs)]
            self._add_step(steps, spec, action=action, reason="tool_call",
                           payload=args, observation=observation, ms=now_ms(t0))
            messages.append(tool_message(call["id"], observation, name=action))
            tool_calls += 1
            if tool.counts_as_search and loop_context is not None:
                loop_context.search_turns += 1
            if max_tool_calls and tool_calls >= max_tool_calls:
                return self._finish(
                    started, spec, model, loop_context, calls=calls, steps=steps,
                    usage=usage, ok=True, decision=None, stop_reason="max_turns")
        return None

    # ---- stream ----

    def _run_stream(self, started: float, spec: LoopSpec, model: str,
                    messages: list[dict], loop_context: LoopContext | None,
                    *, stop_check: Callable[[], bool] | None,
                    on_chunk: Callable[[str], None] | None) -> LoopOutcome:
        calls: list[dict] = []
        if spec.tools:
            self._call_record(calls, spec, model, status="error", ms=0,
                              loop_context=loop_context, error="stream_tools_unsupported")  # noqa: E501
            return self._finish(started, spec, model, loop_context, calls=calls,
                                ok=False, error="stream_tools_unsupported",
                                degraded=True, stop_reason="tool_error")
        usage: dict = {}
        pieces: list[str] = []
        stream_fn = getattr(self.transport, "stream", None) if self.transport else None
        if stream_fn is None:
            call_started = time.perf_counter()
            try:
                resp = self._complete(spec, model, messages,
                                      loop_context=loop_context)
            except Exception as exc:  # noqa: BLE001
                code = getattr(exc, "code", "provider_error")
                self._call_record(calls, spec, model, status="error",
                                  ms=now_ms(call_started),
                                  loop_context=loop_context, error=code)
                return self._finish(started, spec, model, loop_context, calls=calls,
                                    ok=False, error=code, degraded=True)
            if stop_check is not None and stop_check():
                self._call_record(calls, spec, model, status="aborted",
                                  ms=now_ms(call_started), usage=resp.usage,
                                  loop_context=loop_context)
                return self._finish(started, spec, model, loop_context, calls=calls,
                                    ok=False, aborted=True, stop_reason="aborted",
                                    usage=usage)
            pieces.append(resp.text or "")
            _sum_usage(usage, resp.usage)
            if on_chunk:
                on_chunk(resp.text or "")
            self._call_record(calls, spec, model, status="ok",
                              ms=now_ms(call_started), usage=resp.usage,
                              loop_context=loop_context)
            return self._finish(started, spec, model, loop_context, calls=calls,
                                ok=True, text=resp.text or "", stop_reason="sufficient",
                                usage=usage)
        stream_started = time.perf_counter()
        stream_params = {
            "temperature": (spec.temperature if spec.temperature is not None
                            else self.config.temperature),
            "max_tokens": (spec.max_tokens if spec.max_tokens is not None
                           else self.config.max_tokens),
            "timeout_ms": (spec.timeout_ms if spec.timeout_ms is not None
                           else self.config.timeout_ms),
            "response_format": spec.response_format,
            "stream": True,
        }
        stream_request = copy.deepcopy(messages)
        last_finish = None
        try:
            for chunk in stream_fn(
                messages, model=model,
                **{k: v for k, v in stream_params.items() if k != "stream"},
            ):
                if getattr(chunk, "finish_reason", None):
                    last_finish = chunk.finish_reason
                if stop_check is not None and stop_check():
                    self._call_record(calls, spec, model, status="aborted",
                                      ms=now_ms(stream_started), usage=usage,
                                      loop_context=loop_context)
                    self._log_raw_exchange(
                        spec, model, loop_context, stream_request, stream_params,
                        None, {
                            "text": "".join(pieces), "reasoning": "",
                            "finish_reason": last_finish, "usage": usage,
                            "tool_calls": [],
                        }, "aborted", now_ms(stream_started))
                    return self._finish(started, spec, model, loop_context, calls=calls,
                                        ok=False, aborted=True, stop_reason="aborted",
                                        text="".join(pieces), usage=usage)
                text = getattr(chunk, "text", "") or ""
                if text:
                    pieces.append(text)
                    if on_chunk:
                        on_chunk(text)
                _sum_usage(usage, getattr(chunk, "usage", None) or {})
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "provider_error")
            self._call_record(calls, spec, model, status="error",
                              ms=now_ms(stream_started), usage=usage,
                              loop_context=loop_context, error=code)
            self._log_raw_exchange(
                spec, model, loop_context, stream_request, stream_params,
                None, {
                    "text": "".join(pieces), "reasoning": "",
                    "finish_reason": last_finish, "usage": usage,
                    "tool_calls": [],
                }, code, now_ms(stream_started))
            return self._finish(started, spec, model, loop_context, calls=calls,
                                ok=False, error=code, degraded=True,
                                text="".join(pieces), usage=usage)
        text = "".join(pieces)
        self._log_raw_exchange(
            spec, model, loop_context, stream_request, stream_params, None, {
                "text": text, "reasoning": "", "finish_reason": last_finish,
                "usage": usage, "tool_calls": [],
            }, None, now_ms(stream_started))
        self._call_record(calls, spec, model, status="ok",
                          ms=now_ms(stream_started), usage=usage,
                          loop_context=loop_context)
        if not text:
            return self._finish(started, spec, model, loop_context, calls=calls,
                                ok=False, error="empty_response", degraded=True,
                                usage=usage)
        return self._finish(started, spec, model, loop_context, calls=calls,
                            ok=True, text=text, stop_reason="sufficient", usage=usage)

    # ---- helpers ----

    def _add_step(self, steps: list[LoopStep], spec: LoopSpec, **kwargs) -> None:
        step = LoopStep(i=len(steps) + 1, **kwargs)
        steps.append(step)
        self._emit("step", step)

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
        tool_schemas = ([t.openai_schema() for t in spec.tools]
                        if spec.tools else None)
        request_snapshot = copy.deepcopy(messages)
        started = time.perf_counter()
        try:
            resp = self.transport.complete(
                messages, model=model, tools=tool_schemas, **params)
        except Exception as exc:  # noqa: BLE001
            code = getattr(exc, "code", "provider_error")
            self._log_raw_exchange(
                spec, model, loop_context, request_snapshot, params,
                tool_schemas, None, code, now_ms(started))
            raise
        self._log_raw_exchange(
            spec, model, loop_context, request_snapshot, params,
            tool_schemas, {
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
                          tools: list | None, response: Any,
                          error: str | None, ms: int) -> None:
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
                "tools": tools or [],
            },
            "response": response,
            "error": error,
            "ms": int(ms),
        }, transport=self.transport)

    def _call_record(self, calls: list[dict], spec: LoopSpec, model: str, *,
                     status: str, ms: int, usage: dict | None = None,
                     loop_context: LoopContext | None = None,
                     error: str | None = None) -> None:
        record = {
            "call": len(calls) + 1,
            "stage": spec.stage or "unknown",
            "provider": self.provider_name,
            "model": model,
            "status": status,
            "ms": int(ms),
            "degraded": status in ("error", "invalid_json", "invalid_schema",
                                   "invalid_action", "aborted"),
        }
        tools = [t.name for t in spec.tools]
        if spec.stream:
            record["stream"] = True
            record["max_turns"] = spec.max_turns if spec.max_turns is not None else self.config.max_turns
            record["tools"] = []
        elif tools:
            record["max_search_turns"] = (spec.max_search_turns if spec.max_search_turns is not None
                                          else self.config.max_search_turns)
            record["search_turns"] = getattr(loop_context, "search_turns", 0) if loop_context else 0
            record["tools"] = tools
        else:
            record["max_turns"] = spec.max_turns if spec.max_turns is not None else self.config.max_turns
            record["tools"] = []
        if usage:
            record["usage"] = {k: int(v) for k, v in usage.items()
                               if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if error:
            record["error"] = error
        calls.append(record)
        self._emit("llm_call", record)

    def _finish(self, started: float, spec: LoopSpec, model: str,
                loop_context: LoopContext | None, *, calls: list[dict] | None = None,
                steps: list[LoopStep] | None = None, usage: dict | None = None,
                ok: bool = True, decision: dict | None = None,
                validation: dict | None = None, text: str = "",
                stop_reason: str | None = None, degraded: bool = False,
                error: str | None = None, aborted: bool = False) -> LoopOutcome:
        steps = steps or []
        calls = calls or []
        outcome = LoopOutcome(
            ok=ok, decision=decision,
            validation=validation or {"ok": ok, "state": None, "errors": []},
            text=text, stop_reason=stop_reason, steps=steps,
            model=model, provider=self.provider_name, ms=now_ms(started),
            degraded=degraded, error=error, usage=usage or {},
            llm_calls=calls, aborted=aborted,
        )
        if loop_context is not None:
            loop_context.stage = spec.stage or "unknown"
            loop_context.steps.extend(s for s in steps if s not in loop_context.steps)
            loop_context.decision = decision
            loop_context.stop_reason = stop_reason
            loop_context.aborted = aborted
            loop_context.error = error
        return outcome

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
