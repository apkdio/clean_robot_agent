"""上下文历史裁剪与 token 预算控制；模板长相由各 Stage 自己渲染。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from common.config import require_config_value
from common.logging import get_logger
from common.time_utils import format_minute
from context.turn_context import TurnContext

logger = get_logger("context.builder")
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


def _split_summary(raw: list | None, turn_ctx: Any) -> tuple[str, str, list]:
    """拆出最新 summary 与其后的消息；返回 (summary_text, summary_ts, raw_entries)。"""
    items = list(raw or [])
    tc_summary = getattr(turn_ctx, "history_summary", None)
    tc_text = ""
    tc_ts = ""
    if isinstance(tc_summary, dict):
        tc_text = str(tc_summary.get("content") or tc_summary.get("text") or "").strip()
        tc_ts = str(tc_summary.get("ts") or "")
    elif isinstance(tc_summary, str):
        tc_text = tc_summary.strip()

    last_summary_idx = None
    last_summary = None
    for idx, item in enumerate(items):
        if isinstance(item, dict) and str(item.get("role") or "").lower() == "summary":
            last_summary = item
            last_summary_idx = idx

    if last_summary_idx is not None:
        text = str((last_summary or {}).get("content") or "").strip() or tc_text
        ts = str((last_summary or {}).get("ts") or "") or tc_ts
        entries = [it for it in items[last_summary_idx + 1:]
                   if not (isinstance(it, dict)
                           and str(it.get("role") or "").lower() == "summary")]
        return text, ts, entries
    if tc_text:
        covered = None
        if isinstance(tc_summary, dict):
            covered = tc_summary.get("turn_index")
        if isinstance(covered, int) and not isinstance(covered, bool):
            entries = [it for it in items
                       if not (isinstance(it, dict)
                               and str(it.get("role") or "").lower() == "summary")
                       and (it.get("turn_index") is None
                            or not isinstance(it.get("turn_index"), int)
                            or it.get("turn_index") > covered)]
        else:
            entries = items
        return tc_text, tc_ts, entries
    return "", "", items


def _sanitize_history(history: list | None, raw_query: str,
                      current_turn_index: int | None = None) -> list[dict]:
    out = []
    query = (raw_query or "").strip()
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in ("user", "assistant", "tool"):
            continue
        if item.get("blocked"):
            continue
        if (current_turn_index is not None
                and item.get("turn_index") == current_turn_index):
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        row = {"role": role, "content": content}
        if item.get("ts"):
            row["ts"] = item.get("ts")
        if item.get("name"):
            row["name"] = item.get("name")
        out.append(row)
    if out and out[-1].get("role") == "user" and out[-1].get("content") == query:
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
            if remaining > 0 and not selected:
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


def append_message(sink: Any, session_id: str, role: str, content: str,
                   **meta) -> bool:
    """通过注入的 message_sink 写一条消息；sink 缺失/失败只告警不抛出。"""
    if sink is None:
        return False
    fn = getattr(sink, "append_message", None)
    if not callable(fn) and callable(sink):
        fn = sink
    if not callable(fn):
        return False
    try:
        fn(session_id, role, content, **meta)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Context] append %s message failed: %s",
                       role, type(exc).__name__)
        return False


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
        .replace("[历史摘要]", "［历史摘要］")
    )


def format_message_line(item: dict, *, allow_tool: bool = True,
                        max_chars: int | None = None) -> str:
    """格式化单条历史消息行（含可选的时间前缀/工具名）；空内容或未知角色返回空串。"""
    role = str(item.get("role") or "")
    if role not in ("user", "assistant", "tool"):
        return ""
    if role == "tool" and not allow_tool:
        return ""
    content = _escape_history_markers(item.get("content") or "").strip()
    if not content:
        return ""
    if max_chars is not None and max_chars > 0 and len(content) > max_chars:
        content = content[:max_chars]
    if role == "user":
        label = "User"
    elif role == "assistant":
        label = "Assistant"
    else:
        name = str(item.get("name") or "").strip()
        label = ("Tool(%s)" % name) if name else "Tool"
    stamp = format_minute(item.get("ts"))
    prefix = ("[%s] " % stamp) if stamp else ""
    return "%s%s: %s" % (prefix, label, content)


def format_history(entries: list[dict], *,
                   summary_text: str = "", summary_ts: str = "") -> str:
    """将裁剪后的历史消息格式化为带边界的历史文本块（summary 在前，后续 history 在后）。"""
    lines: list[str] = []
    for item in entries or []:
        line = format_message_line(item)
        if line:
            lines.append(line)
    summary = _escape_history_markers(summary_text or "").strip()
    parts: list[str] = []
    if summary:
        stamp = format_minute(summary_ts)
        prefix = ("[%s] " % stamp) if stamp else ""
        parts.append("[历史摘要]\n%sSummary: %s" % (prefix, summary))
    if lines:
        parts.append("[会话开始]\n" + "\n".join(lines) + "\n[会话结束]")
    return "\n\n".join(parts) if parts else "（无历史会话）"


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
    summary_text, summary_ts, raw_entries = _split_summary(raw, turn_ctx)
    entries = _sanitize_history(
        raw_entries, turn_ctx.raw_query,
        getattr(turn_ctx, "turn_index", None))
    selected, truncated = _select_history(
        entries,
        max_msgs=active_budget.max_history_msgs,
        max_tokens=active_budget.max_history_tokens,
    )
    return format_history(
        selected, summary_text=summary_text, summary_ts=summary_ts), {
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
