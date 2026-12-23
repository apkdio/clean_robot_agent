"""Stage 级 LoopContext 生命周期：退出时清空，不跨 Stage。"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from context.turn_context import TurnContext
from provider.types import LoopContext
from trace import store as trace_store


@contextmanager
def stage_loop_context(turn: TurnContext, *, stage: str, phase: str,
                       budgets: dict | None = None) -> Iterator[LoopContext]:
    loop = LoopContext(
        session_id=turn.session_id,
        turn_index=turn.turn_index,
        stage=stage,
        phase=phase,
        budgets=dict(budgets or {}),
        trace_anchor=trace_store.turn_anchor(),
    )
    try:
        yield loop
    finally:
        loop.clear()
