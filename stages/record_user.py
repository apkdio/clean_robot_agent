"""记录用户消息 Stage：通过注入的 message_sink 落盘，不持有存储实现。"""
from __future__ import annotations

from typing import Any

from common.logging import get_logger
from context.turn_context import TurnContext
from stages.contracts import Continue, StageOutcome
from trace import store as trace_store

logger = get_logger("stages.record_user")


def append_message(message_sink: Any, session_id: str, role: str, content: str,
                   **meta) -> None:
    if message_sink is None:
        return
    try:
        if hasattr(message_sink, "append_message"):
            message_sink.append_message(session_id, role, content, **meta)
        elif callable(message_sink):
            message_sink(session_id, role, content, **meta)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[RecordUser] append message failed: %s",
                       type(exc).__name__)


class RecordUserGuard:
    """记录用户消息；只通过注入的 message_sink 写会话，不持有自己的存储。"""

    stage_id = "record_user"
    trace_node = "stage.record_user"

    def __init__(self, message_sink: Any = None):
        self.message_sink = message_sink

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                       trace=trace_store.turn_anchor())
        return Continue(acted=self.message_sink is not None)
