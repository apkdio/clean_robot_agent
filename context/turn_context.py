"""本轮跨 Stage 的业务状态；不放 Prompt、Loop 预算、决策校验器和 trace。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from common.word_dict import EMOTION_PREFIX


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
    turn_index: int | None = None
    raw_query: str = ""
    effective_query: str = ""
    understanding: dict = field(default_factory=dict)
    ops: dict | None = None
    validation: dict = field(default_factory=dict)
    reply_policy: ReplyPolicy = field(default_factory=ReplyPolicy.none)
    direct_answer: dict | None = None
    stage_facts: dict = field(default_factory=dict)
    stop_check: Callable[[], bool] | None = field(
        default=None, repr=False, compare=False)

    @classmethod
    def from_query(cls, session_id: str, query: str,
                   turn_index: int | None = None, *,
                   stop_check: Callable[[], bool] | None = None) -> "TurnContext":
        return cls(session_id=session_id, turn_index=turn_index,
                   raw_query=query or "", effective_query=query or "",
                   stop_check=stop_check)

    @property
    def query_text(self) -> str:
        return self.effective_query or self.raw_query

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
            "raw_query": self.raw_query,
            "effective_query": self.effective_query,
            "understanding": dict(self.understanding),
            "ops": dict(self.ops) if isinstance(self.ops, dict) else None,
            "validation": dict(self.validation),
            "reply_policy": self.reply_policy.to_dict(),
            "direct_answer": bool(self.direct_answer),
        }
