"""上下文层：TC -> SC -> LC 三层运行态、历史/预算裁剪与会话持久化。"""
from context.builder import (
    ContextBudget,
    estimate_tokens,
    fit_context_budget,
    format_history,
    make_history,
    summarize_context,
)
from context.loop_context import LoopContext, LoopResult
from context.stage_context import StageContext
from context.turn_context import ReplyPolicy, TurnContext

__all__ = [
    "ContextBudget",
    "estimate_tokens",
    "fit_context_budget",
    "format_history",
    "make_history",
    "summarize_context",
    "LoopContext",
    "LoopResult",
    "StageContext",
    "ReplyPolicy",
    "TurnContext",
]
