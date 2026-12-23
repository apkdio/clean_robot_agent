"""确定的入口守卫与旧链路前置门适配。"""
from __future__ import annotations

from typing import Any

from common.logging import get_logger
from common.word_dict import BLOCK_INJECT_REPLY, INJECT_RE
from context.turn_context import TurnContext
from stages.contracts import Continue, Finish, StageOutcome
from stages.legacy import LegacyGateAdapter, NullLegacyGateAdapter
from trace import store as trace_store

logger = get_logger("stages.guards")


def _append_message(message_sink: Any, session_id: str, role: str, content: str,
                    **meta) -> None:
    if message_sink is None:
        return
    try:
        if hasattr(message_sink, "append_message"):
            message_sink.append_message(session_id, role, content, **meta)
        elif callable(message_sink):
            message_sink(session_id, role, content, **meta)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Guard] append message failed: %s", type(exc).__name__)


class InjectGuard:
    """代码注入守卫：命中直接拒绝，不进入模型。"""

    def __init__(self, message_sink: Any = None, reply: str = BLOCK_INJECT_REPLY):
        self.message_sink = message_sink
        self.reply = reply

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        text = ctx.raw_query or ctx.effective_query or ""
        hit = bool(INJECT_RE.search(text))
        trace_store.route("inject", hit=hit)
        if not hit:
            return Continue()
        _append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                        blocked="inject", trace=trace_store.turn_anchor())
        trace_store.note_behavior("block_inject")
        logger.warning("[Guard] injection blocked: %s", text[:60])
        return Finish(text=self.reply)


class RecordUserGuard:
    """记录用户消息；只通过注入的 message_sink 写会话，不持有自己的存储。"""

    def __init__(self, message_sink: Any = None):
        self.message_sink = message_sink

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        _append_message(self.message_sink, ctx.session_id, "user", ctx.raw_query,
                        trace=trace_store.turn_anchor())
        return Continue(acted=self.message_sink is not None)


class PendingClarifyGuard:
    """待澄清状态前置：具体分派交给旧链路适配器。"""

    def __init__(self, adapter: LegacyGateAdapter | None = None):
        self.adapter = adapter or NullLegacyGateAdapter()

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        outcome = self.adapter.pending_clarify(ctx)
        return outcome if outcome is not None else Continue()


class ActiveSopGuard:
    """活跃 SOP 前置：具体状态机交给旧链路适配器。"""

    def __init__(self, adapter: LegacyGateAdapter | None = None):
        self.adapter = adapter or NullLegacyGateAdapter()

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        outcome = self.adapter.active_sop(ctx)
        return outcome if outcome is not None else Continue()


class SopRetryGuard:
    """重答重开 SOP 前置：具体重开语义交给旧链路适配器。"""

    def __init__(self, adapter: LegacyGateAdapter | None = None):
        self.adapter = adapter or NullLegacyGateAdapter()

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        outcome = self.adapter.sop_retry(ctx)
        return outcome if outcome is not None else Continue()
