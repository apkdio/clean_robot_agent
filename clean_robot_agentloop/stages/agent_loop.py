"""主 AgentLoop Stage：模型 JSON 决策 + Stage 内校验/修复循环 + 代码分流。"""
from __future__ import annotations

from typing import Any

from common.config import get_loop_config
from common.logging import get_logger
from common.prompts import load_prompt, render_text
from common.word_dict import AFTERSALES_HOTLINE, REFUSE_REPLY, SAFETY_STOP_REPLY
from context import store as session_store
from context.builder import ContextBuilder, summarize_context
from context.lifecycle import stage_loop_context
from context.decision import (
    DecisionValidator,
    ValidationResult,
    build_main_decision_schema,
    render_reason_enums,
)
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, LoopSpec
from provider.validation import validate_schema
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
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


class AgentLoopStage:
    """入参 TurnContext，出参 StageOutcome；模型只产出 JSON，分流由代码决定。"""

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 validator: DecisionValidator | None = None,
                 history_source: Any = None,
                 max_attempts: int | None = None,
                 schema: dict | None = None,
                 system_prompt: str | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.builder = builder or ContextBuilder()
        self.validator = validator or DecisionValidator.from_config()
        from service import bootstrap_services
        bootstrap_services(self.validator.allowed_ops)
        self.history_source = (history_source if history_source is not None
                               else session_store)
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
        with stage_loop_context(
            ctx,
            stage="agent_loop",
            budgets={"max_attempts": self.max_attempts},
        ) as loop:
            return self._run_attempts(ctx, loop)

    def _run_attempts(self, ctx: TurnContext, loop: LoopContext) -> StageOutcome:
        stage_ctx = self.builder.build(
            ctx, self.spec, history_source=self.history_source)
        loop.messages = list(stage_ctx.messages)
        provider_spec = stage_ctx.provider_spec(self.spec)
        stop_check = getattr(ctx, "stop_check", None)

        accepted_decision: dict | None = None
        accepted_validation: ValidationResult | None = None
        last_errors: list[str] = []
        stop_reason = "max_attempts"
        last_attempt_status = "invalid_state"
        last_model = ""
        llm_seq = 0

        for attempt in range(1, self.max_attempts + 1):
            if callable(stop_check) and stop_check():
                last_errors = ["aborted"]
                stop_reason = "aborted"
                self._record_attempt(loop, attempt, False, last_errors,
                                     None, "aborted")
                logger.warning("[AgentLoop] attempt=%d/%d aborted",
                               attempt, self.max_attempts)
                ctx.validation = {
                    "ok": False,
                    "state": "invalid",
                    "errors": ["aborted"],
                }
                loop.stop_reason = "aborted"
                loop.aborted = True
                self._trace_aborted(loop, last_model, self.max_attempts)
                raise TurnStopped()
            trace_store.record_context(summarize_context(
                provider_spec.system, loop.messages,
                stage="agent_loop", attempt=attempt,
                base_summary=stage_ctx.summary,
            ))
            outcome = self.provider.run(
                provider_spec, loop.messages, loop_context=loop,
                stop_check=stop_check)
            raw_text = outcome.text or ""
            if outcome.model:
                last_model = outcome.model

            if outcome.aborted or (callable(stop_check) and stop_check()):
                last_errors = ["aborted"]
                stop_reason = "aborted"
                self._record_attempt(loop, attempt, False, last_errors,
                                     None, "aborted")
                llm_seq = self._emit_llm_calls(outcome, llm_seq, "aborted",
                                               last_errors)
                logger.warning("[AgentLoop] attempt=%d/%d aborted",
                               attempt, self.max_attempts)
                ctx.validation = {
                    "ok": False,
                    "state": "invalid",
                    "errors": ["aborted"],
                }
                loop.stop_reason = "aborted"
                loop.aborted = True
                self._trace_aborted(loop, last_model, self.max_attempts)
                raise TurnStopped()

            if not outcome.ok:
                code = outcome.error or "provider_error"
                last_errors = [code]
                stop_reason = code
                self._record_attempt(loop, attempt, False, last_errors,
                                     None, "provider_error")
                llm_seq = self._emit_llm_calls(outcome, llm_seq, "error",
                                               last_errors)
                logger.warning("[AgentLoop] attempt=%d/%d provider error: %s",
                               attempt, self.max_attempts, code)
                break

            parsed = parse_json_object(raw_text, self.schema)
            trial_state = None
            details: list[str] = []
            if not isinstance(parsed, dict):
                status = "invalid_json"
                last_errors = ["invalid_json"]
            else:
                schema_errors = validate_schema(parsed, self.schema)
                if schema_errors:
                    status = "invalid_schema"
                    last_errors = list(schema_errors)
                else:
                    validation = self.validator.validate(parsed)
                    trial_state = validation.state
                    if validation.state != "invalid":
                        accepted_decision = parsed
                        accepted_validation = validation
                        stop_reason = "sufficient"
                        self._record_attempt(loop, attempt, True, [],
                                             validation.state, "ok")
                        llm_seq = self._emit_llm_calls(
                            outcome, llm_seq, "ok", [])
                        logger.info(
                            "[AgentLoop] attempt=%d/%d accepted state=%s",
                            attempt, self.max_attempts, validation.state)
                        break
                    status = "invalid_state"
                    last_errors = list(validation.errors or ["invalid_state"])

            last_attempt_status = status
            self._record_attempt(loop, attempt, False, last_errors,
                                 trial_state, status)
            llm_seq = self._emit_llm_calls(outcome, llm_seq, status, last_errors)
            logger.warning(
                "[AgentLoop] attempt=%d/%d validation failed: %s (%s)",
                attempt, self.max_attempts, status,
                ", ".join(last_errors)[:200])
            if attempt >= self.max_attempts:
                stop_reason = "max_attempts"
                break
            if raw_text:
                loop.messages.append(assistant_message(raw_text))
            loop.messages.append(user_message(
                self._feedback(status, last_errors, attempt, details)))

        if accepted_decision is not None and accepted_validation is not None:
            result = ctx.apply_decision(accepted_decision, accepted_validation)
            state = result.state
            loop.decision = accepted_decision
            loop.stop_reason = "sufficient"
            self._trace_accepted(ctx, loop, state, last_model, self.max_attempts)
            return self._route_accepted(ctx, state)

        loop.decision = None
        loop.stop_reason = stop_reason
        loop.error = last_errors[0] if last_errors else None
        ctx.validation = {
            "ok": False,
            "state": "invalid",
            "errors": list(last_errors),
        }
        refuse_reason = self._refuse_reason(stop_reason, last_attempt_status,
                                            last_errors)
        self._trace_failure(loop, stop_reason, refuse_reason, last_errors,
                            last_model, self.max_attempts)
        trace_store.route("fallback", kind="refuse", reason=refuse_reason,
                          stop_reason=stop_reason,
                          attempts=len(loop.attempts))
        trace_store.set_outcome("refuse", tag="fallback_refuse", detail={
            "reason": refuse_reason,
            "stop_reason": stop_reason,
        })
        logger.warning(
            "[AgentLoop] refused by fallback: reason=%s stop=%s errors=%s",
            refuse_reason, stop_reason, ", ".join(last_errors)[:200])
        ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    @staticmethod
    def _record_attempt(loop: LoopContext, attempt: int, ok: bool,
                        errors: list[str], decision_state: str | None,
                        status: str) -> None:
        loop.attempts.append({
            "attempt": attempt,
            "ok": bool(ok),
            "status": status,
            "decision_state": decision_state,
            "errors": [str(e) for e in errors[:8]],
        })

    @staticmethod
    def _feedback(status: str, errors: list[str], attempt: int,
                  details: list[str] | None = None) -> str:
        text = ", ".join(str(e) for e in (errors or ["unknown"])[:8])[:400]
        detail_text = "；".join(str(d) for d in (details or [])[:4])[:300]
        if detail_text:
            text = "%s（%s）" % (text, detail_text)
        return (
            "[校验反馈] 上一次输出未通过校验（%s，第 %d 次尝试），错误：%s。"
            "请重新只输出一个满足 schema 和互斥状态规则的 JSON 对象，"
            "不要解释或代码块。"
        ) % (status, attempt, text)

    @staticmethod
    def _emit_llm_calls(outcome: LoopOutcome, seq: int, trace_status: str,
                        errors: list[str]) -> int:
        for record in outcome.llm_calls or []:
            row = dict(record)
            seq += 1
            row["call"] = seq
            row["status"] = trace_status
            if trace_status != "ok":
                row["degraded"] = True
                if errors:
                    row["error"] = str(errors[0])[:120]
            trace_store.llm_call(row)
        return seq

    @staticmethod
    def _trace_accepted(ctx: TurnContext, loop: LoopContext, state: str,
                        model: str, max_attempts: int) -> None:
        understanding = ctx.understanding if isinstance(ctx.understanding, dict) else {}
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
            "model": model,
            "stage": "agent_loop",
            "max_attempts": max_attempts,
            "attempts": len(loop.attempts),
            "attempt_log": list(loop.attempts),
            "stop_reason": "sufficient",
            "state": state,
            "errors": [],
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="ok",
            out={"state": state, "attempts": len(loop.attempts)})

    @staticmethod
    def _trace_aborted(loop: LoopContext, model: str, max_attempts: int) -> None:
        trace_store.agent_loop({
            "provider": "loop",
            "model": model,
            "stage": "agent_loop",
            "max_attempts": max_attempts,
            "attempts": len(loop.attempts),
            "attempt_log": list(loop.attempts),
            "stop_reason": "aborted",
            "state": "invalid",
            "errors": [],
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="degraded",
            out={"state": "aborted", "attempts": len(loop.attempts)})

    @staticmethod
    def _refuse_reason(stop_reason: str, last_status: str,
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

    @staticmethod
    def _trace_failure(loop: LoopContext, stop_reason: str,
                       refuse_reason: str, errors: list[str], model: str,
                       max_attempts: int) -> None:
        clean_errors = [str(e)[:200] for e in errors[:8]]
        trace_store.agent_loop({
            "provider": "loop",
            "model": model,
            "stage": "agent_loop",
            "max_attempts": max_attempts,
            "attempts": len(loop.attempts),
            "attempt_log": list(loop.attempts),
            "stop_reason": stop_reason,
            "state": "invalid",
            "errors": clean_errors,
            "fallback": "refuse",
            "refuse_reason": refuse_reason,
        })
        trace_store.node(
            "agent_loop.decision", kind="decision", status="degraded",
            out={"state": "invalid", "attempts": len(loop.attempts),
                 "refuse_reason": refuse_reason,
                 "errors": clean_errors[:3]})

    @staticmethod
    def _handoff_generation(ctx: TurnContext, text: str,
                            citations: list | None = None) -> StageOutcome:
        ctx.direct_answer = {
            "text": text or "",
            "citations": list(citations or []),
        }
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    def _route_accepted(self, ctx: TurnContext, state: str) -> StageOutcome:
        if state == "safety_stop":
            trace_store.route("safety", hit=True, source="llm")
            trace_store.set_outcome("safety_alert", tag="stop_use_safety")
            return self._handoff_generation(
                ctx, SAFETY_STOP_REPLY.format(hotline=AFTERSALES_HOTLINE))

        if state == "chitchat":
            answer = ctx.direct_answer if isinstance(ctx.direct_answer, dict) else {}
            trace_store.set_outcome("chitchat", tag="chitchat")
            return self._handoff_generation(
                ctx, str(answer.get("text") or ""),
                answer.get("citations") if isinstance(answer.get("citations"), list) else [])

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
