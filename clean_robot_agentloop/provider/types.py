"""LoopProvider 的输入输出契约，不包含业务状态或持久化。"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolResult:
    """工具返回给模型的文本，以及给日志/上层使用的结构化摘要。"""

    text: str
    meta: dict = field(default_factory=dict)


@dataclass
class ToolSpec:
    """Loop 可调用的工具；handler 接收一个参数字典。"""

    name: str
    handler: Callable[[dict], Any]
    description: str = ""
    parameters: dict = field(default_factory=dict)
    counts_as_search: bool = False

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description or "",
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }


@dataclass
class LoopSpec:
    """一个 Stage 内模型循环调用的契约。"""

    stage: str = ""
    system: str = ""
    schema: dict | None = None
    tools: list[ToolSpec] = field(default_factory=list)
    max_turns: int | None = None
    max_search_turns: int | None = None
    max_tool_calls: int | None = None
    timeout_ms: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    model: str | None = None
    stream: bool = False
    invalid_retries: int | None = None
    finish_actions: tuple[str, ...] = ("finish",)
    max_observation_chars: int | None = None
    response_format: dict | None = None

    def tool(self, name: str) -> ToolSpec | None:
        return next((t for t in self.tools if t.name == name), None)


@dataclass
class ProviderConfig:
    provider: str = "openrouter"
    base_url: str = ""
    api_key_env: str = ""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 2048
    timeout_ms: int = 30000
    max_turns: int = 1
    max_search_turns: int = 3
    max_tool_calls: int = 5
    invalid_retries: int = 1
    max_observation_chars: int = 4000

    @classmethod
    def from_dict(cls, data: dict | None) -> "ProviderConfig":
        data = data or {}
        return cls(
            provider=str(data.get("provider") or cls.provider),
            base_url=str(data.get("base_url") or cls.base_url),
            api_key_env=str(data.get("api_key_env") or cls.api_key_env),
            model=str(data.get("model") or cls.model),
            temperature=float(data.get("temperature", cls.temperature)),
            max_tokens=int(data.get("max_tokens", cls.max_tokens)),
            timeout_ms=int(data.get("timeout_ms", cls.timeout_ms)),
            max_turns=int(data.get("max_turns", cls.max_turns)),
            max_search_turns=int(data.get("max_search_turns", cls.max_search_turns)),
            max_tool_calls=int(data.get("max_tool_calls", cls.max_tool_calls)),
            invalid_retries=int(data.get("invalid_retries", cls.invalid_retries)),
            max_observation_chars=int(data.get("max_observation_chars",
                                                 cls.max_observation_chars)),
        )


@dataclass
class LoopStep:
    i: int
    action: str
    reason: str | None = None
    payload: dict = field(default_factory=dict)
    observation: str = ""
    ms: int = 0

    def to_dict(self) -> dict:
        out = {
            "i": self.i,
            "action": self.action,
            "reason": self.reason,
        }
        if self.payload:
            out["payload"] = self.payload
        if self.observation:
            out["observation"] = self.observation[:200]
        if self.ms:
            out["ms"] = int(self.ms)
        return out


@dataclass
class LoopResult:
    """LoopContext 退出循环时交还给 StageContext 结算的不可变结果快照。"""

    stage: str = ""
    ok: bool = False
    aborted: bool = False
    stop_reason: str | None = None
    error: str | None = None
    refuse_reason: str | None = None
    last_model: str = ""
    attempts: list[dict] = field(default_factory=list)
    decision: dict | None = None
    validation: dict = field(default_factory=dict)
    direct_answer: dict | None = None
    direct_reply: bool = False
    behavior: str | None = None
    behavior_detail: dict | None = None
    exec_traces: list[dict] = field(default_factory=list)
    last_args: dict | None = None
    last_outcome: str = "answer"
    had_retryable_error: bool = False
    staged_evidence: list[dict] = field(default_factory=list)
    staged_citations: list[str] = field(default_factory=list)
    staged_retrieval_result: dict = field(default_factory=dict)


@dataclass
class LoopContext:
    """单个 stage 内部的 Loop 运行态；退出即丢弃，不写入会话存储。"""

    session_id: str = ""
    turn_index: int | None = None
    loop_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage: str = ""
    budgets: dict = field(default_factory=dict)
    search_turns: int = 0
    max_observation_chars: int | None = None
    steps: list[LoopStep] = field(default_factory=list)
    evidence: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    exec_traces: list[dict] = field(default_factory=list)
    exec_step: int = 0
    last_model: str = ""
    llm_seq: int = 0
    staged_evidence: list[dict] = field(default_factory=list)
    staged_citations: list[str] = field(default_factory=list)
    staged_retrieval_result: dict = field(default_factory=dict)
    direct_answer: dict | None = None
    direct_reply: bool = False
    behavior: str | None = None
    behavior_detail: dict | None = None
    last_args: dict | None = None
    last_outcome: str = "answer"
    had_retryable_error: bool = False
    validation: dict = field(default_factory=dict)
    decision: dict | None = None
    stop_reason: str | None = None
    aborted: bool = False
    error: str | None = None
    refuse_reason: str | None = None
    trace_anchor: dict = field(default_factory=dict)

    def to_result(self) -> LoopResult:
        """在 clear() 之前导出循环结果快照供 StageContext 结算。"""
        ok = bool(
            not self.aborted
            and self.stop_reason == "sufficient"
            and (self.decision is not None or self.direct_answer is not None)
        )
        return LoopResult(
            stage=self.stage,
            ok=ok,
            aborted=bool(self.aborted),
            stop_reason=self.stop_reason,
            error=self.error,
            refuse_reason=self.refuse_reason,
            last_model=self.last_model,
            attempts=[dict(a) for a in self.attempts],
            decision=dict(self.decision) if isinstance(self.decision, dict) else None,
            validation=dict(self.validation),
            direct_answer=(dict(self.direct_answer)
                           if isinstance(self.direct_answer, dict) else None),
            direct_reply=bool(self.direct_reply),
            behavior=self.behavior,
            behavior_detail=(dict(self.behavior_detail)
                             if isinstance(self.behavior_detail, dict) else None),
            exec_traces=[dict(t) for t in self.exec_traces],
            last_args=(dict(self.last_args)
                       if isinstance(self.last_args, dict) else None),
            last_outcome=self.last_outcome,
            had_retryable_error=bool(self.had_retryable_error),
            staged_evidence=[dict(e) for e in self.staged_evidence],
            staged_citations=list(self.staged_citations),
            staged_retrieval_result=dict(self.staged_retrieval_result),
        )

    def clear(self) -> None:
        """Stage 退出时清空运行态；身份/锚点保留给 finally 之后的日志定位。"""
        self.budgets.clear()
        self.search_turns = 0
        self.max_observation_chars = None
        self.steps.clear()
        self.evidence.clear()
        self.citations.clear()
        self.messages.clear()
        self.attempts.clear()
        self.exec_traces.clear()
        self.exec_step = 0
        self.last_model = ""
        self.llm_seq = 0
        self.staged_evidence.clear()
        self.staged_citations.clear()
        self.staged_retrieval_result.clear()
        self.direct_answer = None
        self.direct_reply = False
        self.behavior = None
        self.behavior_detail = None
        self.last_args = None
        self.last_outcome = "answer"
        self.had_retryable_error = False
        self.validation.clear()
        self.decision = None
        self.stop_reason = None
        self.aborted = False
        self.error = None
        self.refuse_reason = None


@dataclass
class LLMResponse:
    text: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    model: str = ""
    raw: Any = None
    tool_calls: list = field(default_factory=list)
    reasoning: str = ""


@dataclass
class StreamChunk:
    text: str = ""
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    model: str = ""


@dataclass
class LoopOutcome:
    ok: bool = True
    decision: dict | None = None
    validation: dict = field(default_factory=lambda: {
        "ok": True, "state": None, "errors": [],
    })
    text: str = ""
    stop_reason: str | None = None
    steps: list[LoopStep] = field(default_factory=list)
    evidence: list = field(default_factory=list)
    model: str = ""
    provider: str = "loop"
    ms: int = 0
    degraded: bool = False
    error: str | None = None
    usage: dict = field(default_factory=dict)
    llm_calls: list[dict] = field(default_factory=list)
    aborted: bool = False

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "decision": self.decision,
            "validation": self.validation,
            "text": self.text,
            "stop_reason": self.stop_reason,
            "steps": [s.to_dict() if hasattr(s, "to_dict") else s for s in self.steps],
            "evidence": self.evidence,
            "model": self.model,
            "provider": self.provider,
            "ms": self.ms,
            "degraded": self.degraded,
            "error": self.error,
            "usage": self.usage,
            "llm_calls": self.llm_calls,
            "aborted": self.aborted,
        }


def now_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
