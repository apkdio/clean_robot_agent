"""Mock LLM 对话 Stage：写一条 tool 消息并返回模拟助手回复（MVP 占位）。"""
from __future__ import annotations

from context.turn_context import TurnContext
from stages.contracts import Finish, StageOutcome
from stages.guards import _append_message


class MockLLMStage:
    """在真实 AgentLoop Stage 落地前，用它跑通会话落盘与角色归属。"""

    def __init__(self, message_sink=None):
        self.message_sink = message_sink

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        query = ctx.query_text or ctx.raw_query
        _append_message(
            self.message_sink, ctx.session_id, "tool",
            "mock search result: %s" % query,
            tool_call_id="mock_call_1", name="search",
        )
        return Finish(text="模拟回答：收到「%s」，这是一条 mock LLM 回复。" % query)
