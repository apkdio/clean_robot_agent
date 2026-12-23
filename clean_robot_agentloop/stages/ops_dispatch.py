"""Ops 分流 Stage：按 ctx.ops 查执行器注册表，确定性执行或兜底。"""
from __future__ import annotations

from typing import Any

from common.logging import get_logger
from common.word_dict import REFUSE_REPLY
from context.turn_context import TurnContext
from ops import ExecutorRegistry, NotMine, OpError, OpReply
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from trace import store as trace_store

logger = get_logger("stages.ops_dispatch")


class OpsDispatchStage:
    """只做确定性分发，不调用 LLM；args 已由 AgentLoop Stage 校验/归一化。"""

    def __init__(self, registry: ExecutorRegistry | None = None, *,
                 fallback_target: str | None = "retrieval"):
        self.registry = registry if registry is not None else ExecutorRegistry()
        self.fallback_target = fallback_target

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        ops = ctx.ops if isinstance(ctx.ops, dict) else {}
        name = str(ops.get("name") or "").strip()
        args = ops.get("args") if isinstance(ops.get("args"), dict) else {}

        if not name:
            trace_store.route("ops", dispatch="missing", outcome="refuse")
            logger.warning("[OpsDispatch] missing op name")
            return Finish(text=REFUSE_REPLY)

        executor = self.registry.get(name)
        if executor is None:
            trace_store.route("ops", dispatch=name, outcome="unregistered")
            logger.warning("[OpsDispatch] unregistered op: %s", name)
            return Finish(text=REFUSE_REPLY)

        try:
            result = executor(ctx, args)
        except Exception as exc:  # noqa: BLE001
            trace_store.route("ops", dispatch=name, outcome="error",
                              error=type(exc).__name__)
            logger.warning("[OpsDispatch] op=%s executor failed: %s",
                           name, type(exc).__name__)
            return Finish(text=REFUSE_REPLY)

        if isinstance(result, NotMine):
            trace_store.route("ops", dispatch=name, outcome="not_mine",
                              reason=result.reason or "-")
            logger.info("[OpsDispatch] op=%s not mine: %s",
                        name, result.reason or "-")
            if self.fallback_target:
                return Continue(handoff=Handoff(
                    target=self.fallback_target, query=ctx.query_text))
            return Finish(text=REFUSE_REPLY)

        if isinstance(result, OpError):
            trace_store.route("ops", dispatch=name, outcome="error",
                              code=result.code,
                              retryable=bool(result.retryable),
                              message=str(result.message)[:160])
            logger.warning("[OpsDispatch] op=%s error code=%s retryable=%s",
                           name, result.code, result.retryable)
            if result.retryable:
                ctx.direct_answer = {"text": result.message, "citations": []}
                trace_store.note_behavior(
                    "ask_clarify", {"ops": name, "code": result.code})
                return Continue(handoff=Handoff(target="generation",
                                                query=ctx.query_text))
            return Finish(text=REFUSE_REPLY)

        if not isinstance(result, OpReply):
            trace_store.route("ops", dispatch=name, outcome="invalid_result",
                              result_type=type(result).__name__)
            logger.warning("[OpsDispatch] op=%s returned invalid result: %s",
                           name, type(result).__name__)
            return Finish(text=REFUSE_REPLY)

        facts: dict[str, Any] = {
            "dispatch": name,
            "outcome": "handoff" if result.handoff is not None else "reply",
        }
        if result.handoff is None:
            facts["next"] = "generation"
        if isinstance(result.trace, dict):
            facts.update(result.trace)
        trace_store.route("ops", **facts)
        if result.behavior:
            trace_store.note_behavior(result.behavior, result.behavior_detail)
        logger.info("[OpsDispatch] op=%s -> %s", name,
                    "handoff:%s" % result.handoff.target
                    if result.handoff is not None else "generation")

        if result.handoff is not None:
            return Continue(prefix=result.text, handoff=result.handoff)
        ctx.direct_answer = {"text": result.text or "", "citations": []}
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))
