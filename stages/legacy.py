"""旧链路前置门适配接口；具体 SOP/clarify 执行器后续接入。"""
from __future__ import annotations

from typing import Protocol

from context.turn_context import TurnContext
from stages.contracts import StageOutcome


class LegacyGateAdapter(Protocol):
    """旧链路有状态门的统一接缝；返回 None 表示本轮不由该门接管。"""

    def pending_clarify(self, ctx: TurnContext) -> StageOutcome | None:
        ...

    def active_sop(self, ctx: TurnContext) -> StageOutcome | None:
        ...

    def sop_retry(self, ctx: TurnContext) -> StageOutcome | None:
        ...


class NullLegacyGateAdapter:
    """未迁移旧业务时的空适配器：所有门前置直接继续。"""

    def pending_clarify(self, ctx: TurnContext) -> StageOutcome | None:
        return None

    def active_sop(self, ctx: TurnContext) -> StageOutcome | None:
        return None

    def sop_retry(self, ctx: TurnContext) -> StageOutcome | None:
        return None
