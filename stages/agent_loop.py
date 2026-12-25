"""主 AgentLoop Stage：基于 SC -> LC -> SC 骨架的模型决策与校验/修复循环。"""
from __future__ import annotations

from typing import Any

from common.config import get_loop_config
from common.logging import get_logger
from common.prompts import load_prompt, render_text
from common.word_dict import AFTERSALES_HOTLINE, REFUSE_REPLY, SAFETY_STOP_REPLY
from context import store as session_store
from context.builder import ContextBuilder
from context.decision import (
    DecisionValidator,
    build_main_decision_schema,
    render_reason_enums,
)
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider, parse_json_object
from provider.types import LoopContext, LoopOutcome, LoopResult, LoopSpec
from provider.validation import validate_schema
from stages.contracts import Continue, Handoff, StageOutcome
from stages.loop_base import LoopStageBase, ParsedLoopStep
from trace import sidecar
from trace import store as trace_store

logger = get_logger("stages.agent_loop")

DEFAULT_MAIN_SYSTEM_PROMPT = (
    "你是扫地机器人客服的主决策助手。读取最近对话与当前 query，输出一个 MainDecision JSON；"
    "只输出 JSON 对象，不要解释或代码块。\n\n"
    "可用的 ops.name：\n$tool_menu\n\n"
    "reason 枚举：\n$reason_enums"
)


def _default_system_prompt(allowed_ops=None) -> str:
    template = load_prompt("main_decision", DEFAULT_MAIN_SYSTEM_PROMPT)
    if allowed_ops is None:
        return template
    from service import render_tool_menu

    return render_text("main_decision", template, {
        "tool_menu": render_tool_menu(allowed_ops),
        "reason_enums": render_reason_enums(),
    })


HANDOFF_TARGETS = {
    "knowledge_search": "ops_loop",
    "execute_ops": "ops_loop",
}

DEFAULT_MAX_ATTEMPTS = 3


class AgentLoopStage(LoopStageBase):
    """入参 TurnContext，出参 StageOutcome；模型只产出 JSON，分流由代码决定。"""

    stage_name = "agent_loop"

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 validator: DecisionValidator | None = None,
                 history_source: Any = None,
                 max_attempts: int | None = None,
                 schema: dict | None = None,
                 system_prompt: str | None = None):
        active_provider = provider if provider is not None else LoopProvider()
        active_history = (history_source if history_source is not None
                          else session_store)
        super().__init__(
            provider=active_provider,
            builder=builder,
            history_source=active_history,
            logger=logger,
        )
        self.validator = validator or DecisionValidator.from_config()
        from service import bootstrap_services
        bootstrap_services(self.validator.allowed_ops)
        if max_attempts is None:
            max_attempts = get_loop_config().get(
                "agent_max_attempts", DEFAULT_MAX_ATTEMPTS)
        self.max_attempts = max(1, int(max_attempts))
        self.schema = (schema if schema is not None
                       else build_main_decision_schema(self.validator.allowed_ops))
        self.spec = LoopSpec(
            stage="agent_loop",
            system=(system_prompt if system_prompt is not None
                    else _default_system_prompt(self.validator.allowed_ops)),
            schema=self.schema,
            max_turns=1,
            tools=[],
            invalid_retries=0,
        )

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        return self._run_loop_stage(
            ctx, self.spec,
            max_turns=self.max_attempts,
            budgets={"max_attempts": self.max_attempts},
        )

    def _parse_and_validate_step(self, raw_text: str) -> ParsedLoopStep:
        parsed = parse_json_object(raw_text, self.schema)
        if not isinstance(parsed, dict):
            return ParsedLoopStep(
                ok=False, status="invalid_json", errors=["invalid_json"])
        schema_errors = validate_schema(parsed, self.schema)
        if schema_errors:
            return ParsedLoopStep(
                ok=False, status="invalid_schema", errors=list(schema_errors))
        validation = self.validator.validate(parsed)
        if validation.state != "invalid":
            return ParsedLoopStep(
                ok=True,
                is_terminal=True,
                decision=parsed,
                validation=validation,
                decision_state=validation.state,
            )
        return ParsedLoopStep(
            ok=False,
            status="invalid_state",
            decision_state=validation.state,
            errors=list(validation.errors or ["invalid_state"]),
        )

    def _accept_terminal_in_lc(self, lc: LoopContext, attempt: int,
                               outcome: LoopOutcome,
                               parsed: ParsedLoopStep) -> None:
        self._record_attempt(lc, attempt, True, [],
                             parsed.decision_state, "ok")
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "ok", [])
        lc.decision = parsed.decision
        lc.validation = (parsed.validation.to_dict()
                         if hasattr(parsed.validation, "to_dict")
                         else dict(parsed.validation or {}))
        lc.stop_reason = "sufficient"
        self.logger.info(
            "[AgentLoop] attempt=%d/%d accepted state=%s",
            attempt, self.max_attempts, parsed.decision_state)

    def _record_invalid_attempt(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome,
                                parsed: ParsedLoopStep, *,
                                op_name: str | None) -> None:
        errors = list(parsed.errors or [parsed.status or "invalid_state"])
        self._record_attempt(
            lc, attempt, False, errors, parsed.decision_state, parsed.status)
        lc.llm_seq = self._emit_llm_calls(
            outcome, lc.llm_seq, parsed.status, errors)
        sidecar.event(
            "attempt", stage="agent_loop", attempt=attempt,
            status=parsed.status, errors=errors[:4],
        )
        self.logger.warning(
            "[AgentLoop] attempt=%d/%d validation failed: %s (%s)",
            attempt, self.max_attempts, parsed.status,
            ", ".join(errors)[:200])

    @staticmethod
    def _record_attempt(lc: LoopContext, attempt: int, ok: bool,
                        errors: list[str], decision_state: str | None,
                        status: str) -> None:
        lc.attempts.append({
            "attempt": attempt,
            "ok": bool(ok),
            "status": status,
            "decision_state": decision_state,
            "errors": [str(e) for e in errors[:8]],
        })

    def _invalid_feedback(self, status: str, errors: list[str], attempt: int,
                          details: list[str], max_turns: int, *,
                          supports_direct_reply: bool = False) -> str:
        text = ", ".join(str(e) for e in (errors or ["unknown"])[:8])[:400]
        detail_text = "；".join(str(d) for d in (details or [])[:4])[:300]
        if detail_text:
            text = "%s（%s）" % (text, detail_text)
        return (
            "[校验反馈] 上一次输出未通过校验（%s，第 %d 次尝试），错误：%s。"
            "请重新只输出一个满足 schema 和互斥状态规则的 JSON 对象，"
            "不要解释或代码块。"
        ) % (status, attempt, text)

    def _mark_lc_aborted(self, lc: LoopContext, attempt: int,
                         outcome: LoopOutcome | None, *,
                         op_name: str | None) -> None:
        self._record_attempt(lc, attempt, False, ["aborted"], None, "aborted")
        lc.llm_seq = self._emit_llm_calls(
            outcome, lc.llm_seq, "aborted", ["aborted"])
        lc.stop_reason = "aborted"
        lc.aborted = True
        lc.error = "aborted"
        self.logger.warning("[AgentLoop] attempt=%d/%d aborted",
                            attempt, self.max_attempts)

    def _mark_lc_provider_error(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome, code: str, *,
                                op_name: str | None) -> None:
        self._record_attempt(lc, attempt, False, [code], None, "provider_error")
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "error", [code])
        lc.stop_reason = code
        lc.error = code
        lc.refuse_reason = code
        lc.validation = {"ok": False, "state": "invalid", "errors": [code]}
        self.logger.warning("[AgentLoop] attempt=%d/%d provider error: %s",
                            attempt, self.max_attempts, code)

    def _compute_refuse_reason(self, stop_reason: str, last_status: str,
                               errors: list[str]) -> str:
        if stop_reason == "max_attempts":
            if last_status in ("invalid_json", "invalid_schema",
                               "invalid_state", "invalid_args"):
                return last_status
            return "max_attempts"
        if stop_reason == "validation_error":
            first = str(errors[0]) if errors else ""
            if first == "unknown_op":
                return "op_not_recognized"
            if first in ("invalid_args", "validation_error"):
                return first
            return "validation_error"
        return stop_reason or "invalid_state"

    def _write_aborted_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        trace_store.agent_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "agent_loop",
            "max_attempts": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "aborted",
            "state": "invalid",
            "errors": [],
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="degraded",
            out={"state": "aborted", "attempts": len(loop_result.attempts)})

    def _write_success_trace(self, ctx: TurnContext, loop_result: LoopResult,
                             max_turns: int, *, op_name: str | None) -> None:
        state = str((ctx.validation or {}).get("state") or "")
        understanding = (ctx.understanding
                         if isinstance(ctx.understanding, dict) else {})
        safety = understanding.get("safety")
        rewrite = understanding.get("rewrite")
        ops = ctx.ops if isinstance(ctx.ops, dict) else {}
        trace_store.set_understanding({
            "source": "agent_loop",
            "domain": understanding.get("domain"),
            "safety": safety.get("level") if isinstance(safety, dict) else None,
            "emotion": understanding.get("emotion"),
            "rewrite_changed": (bool(rewrite.get("changed"))
                                if isinstance(rewrite, dict) else False),
            "ops": ops.get("name"),
            "reason": (understanding.get("reason")
                       if isinstance(understanding.get("reason"), dict) else {}),
        })
        trace_store.agent_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "agent_loop",
            "max_attempts": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "sufficient",
            "state": state,
            "errors": [],
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="ok",
            out={"state": state, "attempts": len(loop_result.attempts)})

    def _write_failure_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        stop_reason = loop_result.stop_reason or "invalid_state"
        refuse_reason = loop_result.refuse_reason or stop_reason
        errors = (loop_result.validation or {}).get("errors") or (
            [loop_result.error] if loop_result.error else [])
        clean_errors = [str(e)[:200] for e in errors[:8]]
        trace_store.agent_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "agent_loop",
            "max_attempts": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": stop_reason,
            "state": "invalid",
            "errors": clean_errors,
            "fallback": "refuse",
            "refuse_reason": refuse_reason,
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="degraded",
            out={"state": "invalid", "attempts": len(loop_result.attempts),
                 "refuse_reason": refuse_reason,
                 "errors": clean_errors[:3]})
        trace_store.route("fallback", kind="refuse", reason=refuse_reason,
                          stop_reason=stop_reason,
                          attempts=len(loop_result.attempts))
        trace_store.set_outcome("refuse", tag="fallback_refuse", detail={
            "reason": refuse_reason,
            "stop_reason": stop_reason,
        })
        self.logger.warning(
            "[AgentLoop] refused by fallback: reason=%s stop=%s errors=%s",
            refuse_reason, stop_reason, ", ".join(clean_errors)[:200])

    @staticmethod
    def _handoff_generation(ctx: TurnContext, text: str,
                            citations: list | None = None) -> StageOutcome:
        ctx.direct_answer = {
            "text": text or "",
            "citations": list(citations or []),
        }
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    def _to_success_outcome(self, ctx: TurnContext,
                            loop_result: LoopResult) -> StageOutcome:
        state = str((ctx.validation or {}).get("state") or "")
        if state == "safety_stop":
            trace_store.route("safety", hit=True, source="llm")
            trace_store.set_outcome("safety_alert", tag="stop_use_safety")
            return self._handoff_generation(
                ctx, SAFETY_STOP_REPLY.format(hotline=AFTERSALES_HOTLINE))

        if state == "chitchat":
            answer = (ctx.direct_answer
                      if isinstance(ctx.direct_answer, dict) else {})
            trace_store.set_outcome("chitchat", tag="chitchat")
            cites = (answer.get("citations")
                     if isinstance(answer.get("citations"), list) else [])
            return self._handoff_generation(
                ctx, str(answer.get("text") or ""), cites)

        if state == "refuse":
            trace_store.set_outcome("refuse", tag="refuse_offtopic")
            return self._handoff_generation(ctx, REFUSE_REPLY)

        if state in ("knowledge_search", "execute_ops"):
            ops = ctx.ops if isinstance(ctx.ops, dict) else {}
            op_name = str(ops.get("name") or state)
            trace_store.route_ops({
                "source": "llm",
                "op": op_name,
                "validation": dict(ctx.validation),
                "reason": {"selection": "llm_selected"},
            })
            return Continue(handoff=Handoff(
                target=HANDOFF_TARGETS.get(state, "ops_loop"),
                query=ctx.query_text,
            ))

        return self._handoff_generation(ctx, REFUSE_REPLY)
