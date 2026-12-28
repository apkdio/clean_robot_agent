"""单个 Stage 的生命周期宿主与模型调用上下文视图；退出时清理，不跨 Stage。"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from provider.types import LoopContext, LoopResult


@dataclass
class StageContext:
    stage: str
    system: str = ""
    messages: list[dict] = field(default_factory=list)
    schema: dict | None = None
    tool_names: list[str] = field(default_factory=list)
    budgets: dict = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    sections: list[str] = field(default_factory=list)
    turn_ctx: Any = field(default=None, repr=False, compare=False)
    spec: Any = field(default=None, repr=False, compare=False)
    loop_result: LoopResult | None = field(default=None, repr=False, compare=False)

    def to_messages(self) -> list[dict]:
        out = []
        if self.system:
            out.append({"role": "system", "content": self.system})
        out.extend(dict(m) for m in self.messages)
        return out

    def provider_spec(self, spec: Any = None) -> Any:
        """把构建好的 system 绑定回 LoopSpec，供 LoopProvider 直接使用。"""
        target = spec if spec is not None else self.spec
        if target is None:
            raise ValueError("StageContext.provider_spec 缺少 LoopSpec")
        return dataclasses.replace(target, system=self.system)

    def prepare_prompt(self, builder: Any, turn_ctx: Any, spec: Any, *,
                       history: list[dict] | None = None,
                       history_source: Any = None,
                       state_summary: dict | None = None) -> "StageContext":
        """用 ContextBuilder 构造本 Stage 的系统契约、初始消息与裁剪摘要。"""
        built = builder.build(
            turn_ctx, spec, history=history, history_source=history_source,
            state_summary=state_summary,
        )
        self.turn_ctx = turn_ctx
        self.spec = spec
        self.system = built.system
        self.messages = list(built.messages)
        self.schema = built.schema
        self.tool_names = list(built.tool_names)
        self.budgets = dict(built.budgets)
        self.summary = dict(built.summary)
        self.sections = list(built.sections)
        return self

    @contextmanager
    def open_loop(self, *, budgets: dict | None = None,
                  max_observation_chars: int | None = None) -> Iterator[LoopContext]:
        """开启 Stage 内的 LoopContext，并在退出时保留结果快照与清空运行态。"""
        if self.turn_ctx is None:
            raise ValueError("StageContext.open_loop 需要绑定 TurnContext")
        from context.lifecycle import stage_loop_context

        merged_budgets = dict(self.budgets)
        if budgets:
            merged_budgets.update(budgets)
        with stage_loop_context(self.turn_ctx, stage=self.stage,
                                budgets=merged_budgets) as loop:
            if self.messages:
                loop.messages = list(self.messages)
            if max_observation_chars is not None:
                loop.max_observation_chars = int(max_observation_chars)
            try:
                yield loop
            finally:
                self.loop_result = loop.to_result()

    def clear(self) -> None:
        self.system = ""
        self.messages.clear()
        self.schema = None
        self.tool_names.clear()
        self.budgets.clear()
        self.summary.clear()
        self.sections.clear()
        self.spec = None
        self.loop_result = None
