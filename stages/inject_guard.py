"""注入守卫 Stage：命中注入规则直接拦截拒答，不进入模型。"""
from __future__ import annotations

from typing import Any

from common.logging import get_logger
from common.word_dict import BLOCK_INJECT_REPLY, INJECT_RE
from context.turn_context import TurnContext
from stages.contracts import Continue, Finish, StageOutcome
from stages.record_user import append_message
from trace import store as trace_store

logger = get_logger("stages.inject_guard")


class InjectGuard:
    """代码注入守卫：命中直接返回注入拒答，不进入模型。"""

    stage_id = "inject_guard"
    trace_node = "stage.inject_guard"

    def __init__(self, message_sink: Any = None, reply: str = BLOCK_INJECT_REPLY):
        self.message_sink = message_sink
        self.reply = reply

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        text = ctx.raw_query or ctx.effective_query or ""
        hit = bool(INJECT_RE.search(text))
        trace_store.route("inject", hit=hit)
        if not hit:
            return Continue()
        append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                       blocked="inject", trace=trace_store.turn_anchor())
        trace_store.set_outcome("block_inject", tag="block_inject")
        logger.warning("[Guard] injection blocked: %s", text[:60])
        return Finish(text=self.reply)
