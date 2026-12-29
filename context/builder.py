"""上下文历史裁剪与 token 预算控制；模板长相由各 Stage 自己渲染。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from common.config import require_config_value
from context.turn_context import TurnContext

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def estimate_tokens(text: str) -> int:
    """轻量估算：中文约 1 字 1 token，其它字符约 4 字 1 token。"""
    if not text:
        return 0
    text = str(text)
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return cjk + (other + 3) // 4


@dataclass
class ContextBudget:
    max_history_msgs: int = 8
    max_history_tokens: int = 2000
    max_context_tokens: int = 4000

    @classmethod
    def from_config(cls) -> "ContextBudget":
        return cls(
            max_history_msgs=int(require_config_value("context", "max_history_msgs")),
            max_history_tokens=int(require_config_value("context", "max_history_tokens")),
            max_context_tokens=int(require_config_value("context", "max_context_tokens")),
        )


def _trim_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    marker = "…"
    budget = max(0, max_tokens - estimate_tokens(marker))
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return (text[:lo] + marker) if lo < len(text) else text[:lo]


def _sanitize_history(history: list | None, raw_query: str) -> list[dict]:
    out = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        if item.get("blocked"):
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        out.append({"role": role, "content": content})
    if out and out[-1].get("role") == "user" and out[-1].get("content") == (raw_query or "").strip():
        out.pop()
    return out


def _select_history(entries: list[dict], *, max_msgs: int,
                    max_tokens: int) -> tuple[list[dict], bool]:
    if not entries:
        return [], False
    max_msgs = max(0, max_msgs)
    max_tokens = max(0, max_tokens)
    selected: list[dict] = []
    used = 0
    truncated = False
    for item in reversed(entries):
        if len(selected) >= max_msgs:
            truncated = True
            break
        content = item.get("content") or ""
        cost = estimate_tokens(content)
        if used + cost > max_tokens:
            remaining = max_tokens - used
            if remaining > 0 and not selected and item.get("role") != "tool":
                clipped = _trim_to_tokens(content, remaining)
                if clipped:
                    selected.append({**item, "content": clipped})
            truncated = True
            break
        selected.append(dict(item))
        used += cost
    selected.reverse()
    if len(selected) < len(entries):
        truncated = True
    return selected, truncated


def load_history(source: Any, turn_ctx: Any) -> list[dict]:
    session_id = str(getattr(turn_ctx, "session_id", "") or "")
    if not session_id:
        return []
    try:
        if hasattr(source, "get_recent"):
            return list(source.get_recent(session_id) or [])
        if callable(source):
            return list(source(session_id) or [])
    except Exception:  # noqa: BLE001
        return []
    return []


_load_history = load_history


def last_assistant_text(source: Any, turn_ctx: Any) -> str:
    """从注入的 history_source 中取最近一条 assistant 文本。"""
    if source is None:
        return ""
    for row in reversed(load_history(source, turn_ctx)):
        if isinstance(row, dict) and row.get("role") == "assistant":
            return str(row.get("content") or "")
    return ""


def _escape_history_markers(text: str) -> str:
    return (
        str(text or "")
        .replace("[会话开始]", "［会话开始］")
        .replace("[会话结束]", "［会话结束］")
    )


def format_history(entries: list[dict]) -> str:
    """将裁剪后的历史消息格式化为带边界的历史文本块。"""
    if not entries:
        return "（无历史会话）"
    lines: list[str] = []
    for item in entries:
        role = item.get("role")
        content = _escape_history_markers(item.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            lines.append("User: " + content)
        elif role == "assistant":
            lines.append("Assistant: " + content)
    if not lines:
        return "（无历史会话）"
    return "[会话开始]\n" + "\n".join(lines) + "\n[会话结束]"


def make_history(
    turn_ctx: TurnContext,
    *,
    history: list[dict] | None = None,
    history_source: Any = None,
    budget: ContextBudget | None = None,
) -> tuple[str, dict]:
    """加载、脱敏、按预算裁剪并格式化历史会话，供各 Stage 的 render_stage_prompt 使用。"""
    active_budget = budget or ContextBudget.from_config()
    raw = history
    if raw is None and history_source is not None:
        raw = _load_history(history_source, turn_ctx)
    entries = _sanitize_history(raw or [], turn_ctx.raw_query)
    selected, truncated = _select_history(
        entries,
        max_msgs=active_budget.max_history_msgs,
        max_tokens=active_budget.max_history_tokens,
    )
    return format_history(selected), {
        "history_msgs": len(selected),
        "truncated": bool(truncated),
    }


def _prompt_summary(system: str, messages: list[dict], history_msgs: int,
                    truncated: bool) -> dict:
    text = system + "\n" + "\n".join(
        str(m.get("content") or "") for m in messages)
    return {
        "history_msgs": int(history_msgs),
        "est_tokens": estimate_tokens(text),
        "truncated": bool(truncated),
        "tools": [],
    }


def fit_context_budget(
    system: str,
    messages: list[dict],
    *,
    base_summary: dict | None = None,
    budget: ContextBudget | None = None,
) -> tuple[str, list[dict], dict]:
    """对 Stage 渲染出的 (system, messages) 执行总 token 预算裁剪。"""
    active_budget = budget or ContextBudget.from_config()
    system_text = str(system or "")
    msgs = [dict(m) for m in (messages or [])]
    history_msgs = int((base_summary or {}).get("history_msgs") or 0)
    truncated = bool((base_summary or {}).get("truncated"))

    summary = _prompt_summary(system_text, msgs, history_msgs, truncated)
    max_tokens = max(1, int(active_budget.max_context_tokens))

    while summary["est_tokens"] > max_tokens and len(msgs) > 1:
        msgs = msgs[1:]
        truncated = True
        summary = _prompt_summary(system_text, msgs, history_msgs, truncated)

    if summary["est_tokens"] > max_tokens and msgs:
        last = dict(msgs[-1])
        remaining = max(0, max_tokens - estimate_tokens(system_text) - 16)
        last["content"] = _trim_to_tokens(str(last.get("content") or ""), remaining)
        msgs[-1] = last
        truncated = True
        summary = _prompt_summary(system_text, msgs, history_msgs, truncated)

    if summary["est_tokens"] > max_tokens:
        system_text = _trim_to_tokens(system_text, max(0, max_tokens - 4))
        truncated = True
        summary = _prompt_summary(system_text, msgs, history_msgs, truncated)

    return system_text, msgs, summary


def summarize_context(system: str, messages: list[dict], *,
                      stage: str = "", attempt: int | None = None,
                      base_summary: dict | None = None,
                      op: str | None = None) -> dict:
    """在正式发送给 LLM 前生成一次紧凑的 context 汇总，避免重复记录完整消息体。"""
    text = (system or "") + "\n" + "\n".join(
        str(m.get("content") or "") for m in (messages or []))
    base = base_summary or {}
    row = {
        "stage": stage or "",
        "msgs": len(messages or []),
        "history_msgs": int(base.get("history_msgs") or 0),
        "est_tokens": estimate_tokens(text),
        "truncated": bool(base.get("truncated")),
    }
    if attempt is not None:
        row["attempt"] = int(attempt)
    if op:
        row["op"] = str(op)
    return row
