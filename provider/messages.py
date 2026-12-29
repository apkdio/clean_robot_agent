"""OpenAI-compatible chat messages 的统一构造与规范化。"""
from __future__ import annotations

from typing import Any

VALID_ROLES = ("system", "user", "assistant")


def _content(value: Any) -> str:
    return "" if value is None else str(value)


def system_message(content: str) -> dict:
    return {"role": "system", "content": _content(content)}


def user_message(content: str) -> dict:
    return {"role": "user", "content": _content(content)}


def assistant_message(content: str = "") -> dict:
    return {"role": "assistant", "content": _content(content)}


def normalize_message(message: Any) -> dict | None:
    if not isinstance(message, dict):
        return None
    role = str(message.get("role") or "").strip().lower()
    if role not in VALID_ROLES:
        return None
    return {"role": role, "content": _content(message.get("content"))}


def normalize_messages(messages: list | None) -> list[dict]:
    out = []
    for message in messages or []:
        normalized = normalize_message(message)
        if normalized is not None:
            out.append(normalized)
    return out
