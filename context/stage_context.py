"""单个 Stage 的生命周期宿主与上下文容器（TC -> SC -> LC，退出时自动清理）。"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from context.builder import ContextBudget, fit_context_budget
from context.loop_context import LoopContext, LoopResult
from provider.types import CallSpec


@dataclass
class StageContext:
    stage: str
    turn_ctx: Any = field(default=None, repr=False, compare=False)
    budgets: dict = field(default_factory=dict)
    system: str = ""
    messages: list[dict] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    loop_result: LoopResult | None = field(default=None, repr=False, compare=False)

    def __enter__(self) -> "StageContext":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.clear()

    def to_messages(self) -> list[dict]:
        out = []
        if self.system:
            out.append({"role": "system", "content": self.system})
        out.extend(dict(m) for m in self.messages)
        return out

    def call_spec(self) -> CallSpec:
        """导出当前 Stage 单轮模型调用所需的 (stage, system) 契约。"""
        return CallSpec(stage=self.stage, system=self.system)

    def set_context(
        self,
        *,
        system: str = "",
        user_prompt: str = "",
        messages: list[dict] | None = None,
        turn_ctx: Any = None,
        history_meta: dict | None = None,
        budget: ContextBudget | None = None,
    ) -> "StageContext":
        """接收 Stage 渲染好的系统/用户提示词，执行总 token 预算裁剪并写入 SC。"""
        target_tc = turn_ctx if turn_ctx is not None else self.turn_ctx
        if target_tc is None:
            raise ValueError("StageContext.set_context 需要绑定 TurnContext")
        self.turn_ctx = target_tc
        raw_messages = ([dict(m) for m in messages]
                        if messages is not None
                        else ([{"role": "user", "content": user_prompt}]
                              if user_prompt else []))
        built_system, fitted_messages, summary = fit_context_budget(
            system,
            raw_messages,
            base_summary=history_meta,
            budget=budget,
        )
        self.system = built_system
        self.messages = fitted_messages
        self.summary = summary
        return self

    @contextmanager
    def open_loop(self, *, budgets: dict | None = None,
                  max_observation_chars: int | None = None) -> Iterator[LoopContext]:
        """开启 Stage 内的 LoopContext，退出时冻结 LoopResult 并清空运行态。"""
        if self.turn_ctx is None:
            raise ValueError("StageContext.open_loop 需要绑定 TurnContext")
        merged_budgets = dict(self.budgets)
        if budgets:
            merged_budgets.update(budgets)
        loop = LoopContext(
            session_id=self.turn_ctx.session_id,
            turn_index=self.turn_ctx.turn_index,
            stage=self.stage,
            budgets=merged_budgets,
        )
        if self.messages:
            loop.messages = list(self.messages)
        if max_observation_chars is not None:
            loop.max_observation_chars = int(max_observation_chars)
        try:
            yield loop
        finally:
            self.loop_result = loop.to_result()
            loop.clear()

    def clear(self) -> None:
        self.system = ""
        self.messages.clear()
        self.budgets.clear()
        self.summary.clear()
        self.loop_result = None
