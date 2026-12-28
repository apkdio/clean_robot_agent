"""Stage 与 Loop 上下文生命周期：TC -> SC -> LC，退出时清空，不跨 Stage。"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from context.stage_context import StageContext
from context.turn_context import TurnContext
from provider.types import LoopContext
from trace import store as trace_store


@contextmanager
def stage_context(turn_ctx: TurnContext, *, stage: str,
                  budgets: dict | None = None) -> Iterator[StageContext]:
    sc = StageContext(
        stage=stage,
        budgets=dict(budgets or {}),
        turn_ctx=turn_ctx,
    )
    try:
        yield sc
    finally:
        sc.clear()


@contextmanager
def stage_loop_context(turn_ctx: TurnContext, *, stage: str,
                       budgets: dict | None = None) -> Iterator[LoopContext]:
    loop = LoopContext(
        session_id=turn_ctx.session_id,
        turn_index=turn_ctx.turn_index,
        stage=stage,
        budgets=dict(budgets or {}),
        trace_anchor=trace_store.turn_anchor(),
    )
    try:
        yield loop
    finally:
        loop.clear()
