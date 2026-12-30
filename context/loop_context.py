"""单个 Stage 内部的 Loop 运行态（LC）与退出结果快照（LoopResult）。"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LoopResult:
    """LoopContext 退出循环时交还给 Stage 结算的不可变结果快照。"""

    stage: str = ""
    ok: bool = False
    aborted: bool = False
    stop_reason: str | None = None
    error: str | None = None
    refuse_reason: str | None = None
    last_model: str = ""
    attempts: list[dict] = field(default_factory=list)
    exec_traces: list[dict] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopContext:
    """单个 stage 内部的 Loop 运行态；退出即丢弃，不写入会话存储。"""

    session_id: str = ""
    turn_index: int | None = None
    trace_index: int | None = None
    loop_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    stage: str = ""
    budgets: dict = field(default_factory=dict)
    max_observation_chars: int | None = None
    messages: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    exec_traces: list[dict] = field(default_factory=list)
    exec_step: int = 0
    last_model: str = ""
    llm_seq: int = 0
    artifacts: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    aborted: bool = False
    error: str | None = None
    refuse_reason: str | None = None

    def to_result(self) -> LoopResult:
        """在 clear() 之前导出循环结果快照供 Stage 结算。"""
        ok = bool(
            not self.aborted
            and self.stop_reason == "sufficient"
            and bool(self.artifacts)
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
            exec_traces=[dict(t) for t in self.exec_traces],
            artifacts={
                k: (dict(v) if isinstance(v, dict)
                    else list(v) if isinstance(v, list) else v)
                for k, v in self.artifacts.items()
            },
        )

    def clear(self) -> None:
        """Stage 退出时清空运行态；身份/锚点保留给 finally 之后的日志定位。"""
        self.budgets.clear()
        self.max_observation_chars = None
        self.messages.clear()
        self.attempts.clear()
        self.exec_traces.clear()
        self.exec_step = 0
        self.last_model = ""
        self.llm_seq = 0
        self.artifacts.clear()
        self.stop_reason = None
        self.aborted = False
        self.error = None
        self.refuse_reason = None
