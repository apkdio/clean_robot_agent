"""本轮跨 Stage 的业务状态；不放 Prompt、Loop 预算和 trace。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from common.word_dict import EMOTION_PREFIX
from context.decision import DecisionValidator, ValidationResult, validate_main_decision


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
    retrieval_result: dict = field(default_factory=dict)
    evidence: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    selected_chunks: list[dict] = field(default_factory=list)
    direct_answer: dict | None = None
    handoff: Any = None
    state_summary: dict = field(default_factory=dict)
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
                       validator: DecisionValidator | None = None,
                       emotion_prefix: str | None = None) -> ValidationResult:
        if validation is None:
            result = (validator.validate(decision) if validator
                      else validate_main_decision(decision))
        elif isinstance(validation, ValidationResult):
            result = validation
        elif isinstance(validation, dict):
            result = ValidationResult(
                ok=bool(validation.get("ok")),
                state=str(validation.get("state") or "invalid"),
                errors=list(validation.get("errors") or []),
            )
        else:
            result = validate_main_decision(decision)
        self.validation = result.to_dict()
        if result.state == "invalid":
            return result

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
        if rewrite_text:
            self.effective_query = rewrite_text
        else:
            self.effective_query = self.raw_query

        if result.state == "safety_stop":
            self.ops = None
            self.direct_answer = None
            self.reply_policy = ReplyPolicy.none()
            return result

        if result.state in ("execute_ops", "knowledge_search"):
            ops = data.get("ops") if isinstance(data.get("ops"), dict) else {}
            name = str(ops.get("name") or "").strip()
            self.ops = {"name": name} if name else None
            self.direct_answer = None
        elif result.state == "chitchat":
            self.ops = None
            self.direct_answer = data.get("answer") if isinstance(data.get("answer"), dict) else None
        else:
            self.ops = None
            self.direct_answer = None

        if data.get("emotion") == "bad":
            self.reply_policy = ReplyPolicy.emotion(emotion_prefix or EMOTION_PREFIX)
        else:
            self.reply_policy = ReplyPolicy.none()
        return result

    def project_retrieval(self, result: Any) -> None:
        data = result.to_dict() if hasattr(result, "to_dict") else (result or {})
        if not isinstance(data, dict):
            data = {}
        self.retrieval_result = {
            "status": data.get("status"),
            "stop_reason": data.get("stop_reason"),
            "error": data.get("error"),
            "no_recall_cause": data.get("no_recall_cause"),
            "evidence_status": data.get("evidence_status"),
            "search_turns": data.get("search_turns"),
            "usable_chunks": data.get("usable_chunks"),
            "supporting_chunks": data.get("supporting_chunks"),
        }
        self.evidence = list(data.get("evidence") or [])
        self.citations = list(data.get("citations") or [])
        self.selected_chunks = list(data.get("selected_chunks") or [])

    def project_handoff(self, handoff: Any) -> None:
        self.handoff = handoff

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
            "retrieval": dict(self.retrieval_result),
            "evidence_n": len(self.evidence),
            "citations": list(self.citations),
            "direct_answer": bool(self.direct_answer),
        }
