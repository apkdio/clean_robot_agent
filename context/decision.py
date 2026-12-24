"""MainDecision 的互斥状态机：模型输出不可信，合法才允许执行。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from common.config import get_decision_config
from common.word_dict import DOMAIN_FILES
from trace.schema import (
    EMOTION_REASONS,
    MAIN_DOMAIN_REASONS,
    OPS_REASONS,
    REWRITE_REASONS,
    SAFETY_REASONS,
)

DOMAINS = ("robot", "chitchat", "offtopic", "ambiguous")
STATES = ("safety_stop", "chitchat", "refuse", "execute_ops",
          "knowledge_search", "invalid")
DEFAULT_ALLOWED_OPS = (
    "knowledge_search", "find_models", "service_point",
)
DEFAULT_OP_SCHEMAS = {
    "knowledge_search": {
        "type": "object",
        "required": ["query"],
        "properties": {
            "query": {"type": "string", "minLength": 1},
            "domain": {
                "type": ["string", "null"],
                "enum": list(DOMAIN_FILES.keys()) + [None],
            },
        },
    },
}


@dataclass
class ValidationResult:
    ok: bool
    state: str
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "state": self.state, "errors": list(self.errors)}


REASON_ENUMS = (
    ("domain", MAIN_DOMAIN_REASONS),
    ("safety", SAFETY_REASONS),
    ("rewrite", REWRITE_REASONS),
    ("ops", OPS_REASONS),
    ("emotion", EMOTION_REASONS),
)


def render_reason_enums() -> str:
    """生成主决策 prompt 的 reason 枚举段，唯一来源是 trace/schema 闭集。"""
    return "\n".join(
        "  - reason.%s：%s" % (key, " / ".join(values))
        for key, values in REASON_ENUMS
    )


def _default_allowed_ops() -> tuple[str, ...]:
    configured = get_decision_config().get("allowed_ops")
    if isinstance(configured, (list, tuple)) and configured:
        return tuple(str(x) for x in configured)
    return DEFAULT_ALLOWED_OPS


def _default_op_schemas() -> dict:
    return {k: dict(v) for k, v in DEFAULT_OP_SCHEMAS.items()}


def build_main_decision_schema(allowed_ops=None) -> dict:
    """完整的 MainDecision JSON schema；ops 闭集跟随 decision 配置。"""
    ops = list(allowed_ops or _default_allowed_ops())
    return {
        "type": "object",
        "required": [
            "schema_version", "domain", "safety", "rewrite",
            "ops", "answer", "emotion", "confidence", "reason",
        ],
        "properties": {
            "schema_version": {"type": "integer", "enum": [1]},
            "domain": {"type": "string", "enum": list(DOMAINS)},
            "safety": {
                "type": "object",
                "required": ["level", "labels"],
                "properties": {
                    "level": {"type": "string", "enum": ["none", "stop"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
            },
            "rewrite": {
                "type": "object",
                "required": ["text", "changed"],
                "properties": {
                    "text": {"type": "string"},
                    "changed": {"type": "boolean"},
                },
            },
            "ops": {
                "type": ["object", "null"],
                "required": ["name"],
                "properties": {
                    "name": {"type": "string", "enum": ops},
                },
            },
            "answer": {
                "type": ["object", "null"],
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
            "emotion": {"type": "string", "enum": ["good", "bad"]},
            "confidence": {
                "type": "object",
                "properties": {
                    "domain": {"type": ["number", "null"]},
                    "safety": {"type": ["number", "null"]},
                    "ops": {"type": ["number", "null"]},
                },
            },
            "reason": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string",
                               "enum": list(MAIN_DOMAIN_REASONS)},
                    "safety": {"type": "string", "enum": list(SAFETY_REASONS)},
                    "rewrite": {"type": "string", "enum": list(REWRITE_REASONS)},
                    "ops": {"type": "string", "enum": list(OPS_REASONS)},
                    "emotion": {"type": "string", "enum": list(EMOTION_REASONS)},
                },
            },
        },
    }


MAIN_DECISION_SCHEMA = build_main_decision_schema()


class DecisionValidator:
    """按文档 3.4 的规则校验 MainDecision，返回 ValidationResult。"""

    def __init__(self, allowed_ops: tuple[str, ...] | list[str] | None = None,
                 op_schemas: dict | None = None):
        self.allowed_ops = tuple(allowed_ops or _default_allowed_ops())
        self.op_schemas = dict(_default_op_schemas())
        if op_schemas:
            self.op_schemas.update(op_schemas)

    @classmethod
    def from_config(cls) -> "DecisionValidator":
        cfg = get_decision_config()
        return cls(allowed_ops=cfg.get("allowed_ops"),
                   op_schemas=cfg.get("op_schemas"))

    def validate(self, obj: Any) -> ValidationResult:
        if not isinstance(obj, dict):
            return ValidationResult(False, "invalid", ["invalid_json"])

        errors: list[str] = []

        def add(code: str) -> None:
            if code not in errors:
                errors.append(code)

        safety = obj.get("safety")
        if not isinstance(safety, dict) or safety.get("level") not in ("none", "stop"):
            return ValidationResult(False, "invalid", ["state_conflict"])
        if not isinstance(safety.get("labels", []), list):
            add("state_conflict")
        if safety.get("level") == "stop":
            if obj.get("ops") is not None or obj.get("answer") is not None:
                add("safety_priority")
            return ValidationResult(not errors, "safety_stop", errors)

        domain = obj.get("domain")
        if domain not in DOMAINS:
            add("state_conflict")
        if obj.get("emotion") not in ("good", "bad"):
            add("state_conflict")
        if "rewrite" in obj and not isinstance(obj.get("rewrite"), dict):
            add("state_conflict")
        if "confidence" in obj and not isinstance(obj.get("confidence"), dict):
            add("state_conflict")
        if "reason" in obj and not isinstance(obj.get("reason"), dict):
            add("state_conflict")

        ops = obj.get("ops")
        answer = obj.get("answer")
        if ops is not None:
            if not isinstance(ops, dict):
                add("state_conflict")
            else:
                name = ops.get("name")
                if not isinstance(name, str) or not name:
                    add("missing_ops")
                elif name not in self.allowed_ops:
                    add("unknown_op")
                # args 由 OpsLoop 加载工具 schema 后提取，executor 自行校验。这里只校验工具枚举。
        if answer is not None and not isinstance(answer, dict):
            add("state_conflict")

        if domain == "chitchat":
            if ops is not None:
                add("state_conflict")
            if answer is None:
                add("missing_answer")
            elif isinstance(answer, dict) and not str(answer.get("text") or "").strip():
                add("missing_answer")
            state = "chitchat"
        elif domain in ("offtopic", "ambiguous"):
            if ops is not None or answer is not None:
                add("state_conflict")
            state = "refuse"
        elif domain == "robot":
            if ops is None:
                add("missing_ops")
            if answer is not None:
                add("answer_ops_conflict")
            if isinstance(ops, dict) and isinstance(ops.get("name"), str):
                state = ("knowledge_search" if ops["name"] == "knowledge_search"
                         else "execute_ops")
            else:
                state = "invalid"
        else:
            state = "invalid"

        if errors:
            state = "invalid"
        return ValidationResult(not errors, state, errors)


def validate_main_decision(obj: Any, *, allowed_ops=None, op_schemas=None) -> ValidationResult:
    return DecisionValidator(allowed_ops=allowed_ops, op_schemas=op_schemas).validate(obj)
