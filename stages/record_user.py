"""记录用户消息 Stage：通过注入的 message_sink 落盘，不持有存储实现。"""
from __future__ import annotations

from typing import Any

from context.builder import append_message
from context.turn_context import TurnContext
from stages.contracts import Continue, StageOutcome


class RecordUserGuard:
    """记录用户消息；只通过注入的 message_sink 写会话，不持有自己的存储。"""

    stage_id = "record_user"
    trace_node = "stage.record_user"

    def __init__(self, message_sink: Any = None):
        self.message_sink = message_sink

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                       **ctx.message_meta())
        return Continue(acted=self.message_sink is not None)
