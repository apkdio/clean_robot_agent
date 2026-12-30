"""本轮跨 Stage 的业务状态；不放 Prompt、Loop 预算、决策校验器和 trace。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from common.word_dict import EMOTION_PREFIX

_TITLE_CLEAN_RE = re.compile(r'["\'《》“”‘’「」【】\n\r\t。，！？,.!?]')
_TITLE_PREFIX_RE = re.compile(r"^(?:会话|对话)?标题[：:]\s*")


def _normalize_session_title(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = _TITLE_CLEAN_RE.sub("", raw).strip()
    text = _TITLE_PREFIX_RE.sub("", text).strip()
    return text[:20]


def _normalize_validation(validation: Any) -> dict:
    if isinstance(validation, dict):
        return {
            "ok": bool(validation.get("ok")),
            "state": str(validation.get("state") or "invalid"),
            "errors": list(validation.get("errors") or []),
        }
    if validation is not None and hasattr(validation, "state"):
        return {
            "ok": bool(getattr(validation, "ok", False)),
            "state": str(getattr(validation, "state") or "invalid"),
            "errors": list(getattr(validation, "errors", []) or []),
        }
    return {"ok": False, "state": "invalid", "errors": ["missing_validation"]}


@dataclass(frozen=True)
class ReplyPolicy:
    prefix_kind: str = "none"
    prefix_text: str = ""

    def __post_init__(self):
        if self.prefix_kind not in ("none", "emotion"):
            raise ValueError("ReplyPolicy.prefix_kind 不在闭集内：%r" % self.prefix_kind)
        if self.prefix_kind == "none" and self.prefix_text:
            raise ValueError("prefix_kind=none 时 prefix_text 必须为空")
        if self.prefix_kind == "emotion" and not self.prefix_text:
            raise ValueError("emotion prefix 必须带固定话术")

    @classmethod
    def none(cls) -> "ReplyPolicy":
        return cls()

    @classmethod
    def emotion(cls, text: str = EMOTION_PREFIX) -> "ReplyPolicy":
        return cls(prefix_kind="emotion", prefix_text=text)

    def apply(self, text: str) -> str:
        if not self.prefix_text:
            return text
        return self.prefix_text + "\n\n" + text if text else self.prefix_text

    def to_dict(self) -> dict:
        return {"prefix_kind": self.prefix_kind, "prefix_text": self.prefix_text}


@dataclass
class TurnContext:
    session_id: str = ""
    turn_index: int | None = None          # context 轮次（重答覆盖复用）
    trace_index: int | None = None         # 本次尝试的 trace_index
    trace_indices: list[int] = field(default_factory=list)  # 本 context 轮关联的全部 trace_index
    trace_file: str = ""                   # <YYYYMMDD>/<session_id>
    retry: bool = False
    raw_query: str = ""
    effective_query: str = ""
    need_session_title: bool = False
    session_title: str = ""
    understanding: dict = field(default_factory=dict)
    ops: dict | None = None
    validation: dict = field(default_factory=dict)
    reply_policy: ReplyPolicy = field(default_factory=ReplyPolicy.none)
    direct_answer: dict | None = None
    history_summary: dict | None = None
    stage_facts: dict = field(default_factory=dict)
    stop_check: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False)

    @classmethod
    def from_query(cls, session_id: str, query: str,
                   turn_index: int | None = None, *,
                   trace_index: int | None = None,
                   trace_indices: list[int] | None = None,
                   trace_file: str = "",
                   retry: bool = False,
                   history_summary: dict | None = None,
                   need_session_title: bool = False,
                   stop_check: Callable[[], bool] | None = None) -> "TurnContext":
        indices = (list(trace_indices) if trace_indices is not None
                   else ([trace_index] if isinstance(trace_index, int) else []))
        return cls(session_id=session_id, turn_index=turn_index,
                   trace_index=trace_index, trace_indices=indices,
                   trace_file=trace_file, retry=bool(retry),
                   raw_query=query or "", effective_query=query or "",
                   need_session_title=bool(need_session_title),
                   history_summary=history_summary, stop_check=stop_check)

    @property
    def query_text(self) -> str:
        return self.effective_query or self.raw_query

    def message_meta(self) -> dict:
        """落盘消息共用的轮次/trace 元数据。"""
        meta: dict[str, Any] = {}
        if self.turn_index is not None:
            meta["turn_index"] = int(self.turn_index)
        if self.trace_file:
            meta["trace_file"] = self.trace_file
        if self.trace_indices:
            meta["trace_index"] = list(self.trace_indices)
        elif self.trace_index is not None:
            meta["trace_index"] = [int(self.trace_index)]
        if self.retry:
            meta["retry"] = True
        return meta

    def apply_decision(self, decision: Any, validation: Any = None, *,
                       emotion_prefix: str | None = None) -> dict:
        """把已校验通过的决策结果投影到 TurnContext；未通过校验时不投影业务字段。"""
        result = _normalize_validation(validation)
        self.validation = dict(result)
        state = result["state"]
        if state == "invalid":
            return dict(result)

        data = decision if isinstance(decision, dict) else {}
        self.understanding = {
            "domain": data.get("domain"),
            "safety": data.get("safety") or {},
            "rewrite": data.get("rewrite") or {},
            "emotion": data.get("emotion"),
            "confidence": data.get("confidence") or {},
            "reason": data.get("reason") or {},
        }
        rewrite = data.get("rewrite") if isinstance(data.get("rewrite"), dict) else {}
        rewrite_text = str(rewrite.get("text") or "").strip()
        self.effective_query = rewrite_text or self.raw_query
        self.session_title = (
            _normalize_session_title(data.get("session_title"))
            if self.need_session_title else ""
        )

        if state == "safety_stop":
            self.ops = None
            self.direct_answer = None
            self.reply_policy = ReplyPolicy.none()
            return dict(result)

        if state == "execute_ops":
            ops = data.get("ops") if isinstance(data.get("ops"), dict) else {}
            name = str(ops.get("name") or "").strip()
            self.ops = {"name": name} if name else None
            self.direct_answer = None
        elif state == "chitchat":
            self.ops = None
            self.direct_answer = (data.get("answer")
                                  if isinstance(data.get("answer"), dict) else None)
        else:
            self.ops = None
            self.direct_answer = None

        if data.get("emotion") == "bad":
            self.reply_policy = ReplyPolicy.emotion(emotion_prefix or EMOTION_PREFIX)
        else:
            self.reply_policy = ReplyPolicy.none()
        return dict(result)

    def apply_prefix(self, text: str) -> str:
        return self.reply_policy.apply(text)

    def snapshot(self) -> dict:
        """可进日志/trace 的摘要，不含 Prompt、完整证据和密钥。"""
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "trace_index": self.trace_index,
            "trace_indices": list(self.trace_indices),
            "trace_file": self.trace_file,
            "retry": bool(self.retry),
            "raw_query": self.raw_query,
            "effective_query": self.effective_query,
            "session_title": self.session_title,
            "understanding": dict(self.understanding),
            "ops": dict(self.ops) if isinstance(self.ops, dict) else None,
            "validation": dict(self.validation),
            "reply_policy": self.reply_policy.to_dict(),
            "direct_answer": bool(self.direct_answer),
            "has_summary": bool(self.history_summary),
        }
