"""OpenAI-compatible chat messages 的统一构造与规范化。"""
from __future__ import annotations

from typing import Any

VALID_ROLES = ("system", "user", "assistant", "tool")


def _content(value: Any) -> str:
    return "" if value is None else str(value)


def system_message(content: str) -> dict:
    return {"role": "system", "content": _content(content)}


def user_message(content: str) -> dict:
    return {"role": "user", "content": _content(content)}


def assistant_message(content: str = "", tool_calls: list[dict] | None = None) -> dict:
    msg = {"role": "assistant", "content": _content(content)}
    if tool_calls:
        msg["tool_calls"] = [dict(call) for call in tool_calls]
    return msg


def tool_message(tool_call_id: str, content: str, name: str | None = None) -> dict:
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
        raise ValueError("tool 消息必须带 tool_call_id")
    msg = {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": _content(content),
    }
    if name:
        msg["name"] = str(name)
    return msg


def normalize_message(message: Any) -> dict | None:
    if not isinstance(message, dict):
        return None
    role = str(message.get("role") or "").strip().lower()
    if role not in VALID_ROLES:
        return None
    out = {"role": role, "content": _content(message.get("content"))}
    if role == "assistant":
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            out["tool_calls"] = [dict(c) for c in tool_calls if isinstance(c, dict)]
    elif role == "tool":
        call_id = message.get("tool_call_id")
        if not isinstance(call_id, str) or not call_id.strip():
            return None
        out["tool_call_id"] = call_id
        if message.get("name"):
            out["name"] = str(message["name"])
    return out


def normalize_messages(messages: list | None) -> list[dict]:
    out = []
    for message in messages or []:
        normalized = normalize_message(message)
        if normalized is not None:
            out.append(normalized)
    return out


def tool_call_name(call: dict) -> str:
    fn = call.get("function") if isinstance(call, dict) else None
    return str((fn or {}).get("name") or "").strip()


def tool_call_arguments(call: dict) -> str:
    fn = call.get("function") if isinstance(call, dict) else None
    args = (fn or {}).get("arguments")
    if isinstance(args, str):
        return args
    if args is None:
        return "{}"
    import json

    return json.dumps(args, ensure_ascii=False)
