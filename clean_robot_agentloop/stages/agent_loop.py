"""主 AgentLoop Stage：模型 JSON 决策 + Stage 内校验/修复循环 + 代码分流。"""
from __future__ import annotations

from typing import Any

from common.logging import get_logger
from common.prompts import load_prompt
from common.word_dict import AFTERSALES_HOTLINE, REFUSE_REPLY, SAFETY_STOP_REPLY
from service import service_prompt_block
from context import store as session_store
from context.builder import ContextBuilder
from context.decision import (
    DecisionValidator,
    ValidationResult,
    build_main_decision_schema,
)
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, PhaseSpec
from provider.validation import validate_schema
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from trace import store as trace_store
from validation import OpValidationHarness

logger = get_logger("stages.agent_loop")

DEFAULT_MAIN_SYSTEM_PROMPT = (
    "你是扫地机器人客服的主决策助手。读取最近对话与当前 query，输出一个 MainDecision JSON；"
    "只输出 JSON 对象，不要解释或代码块。"
)


def _default_system_prompt() -> str:
    base = load_prompt("main_decision", DEFAULT_MAIN_SYSTEM_PROMPT)
    services = service_prompt_block()
    return base + ("\n\n## 服务参数规范\n\n" + services if services else "")

HANDOFF_TARGETS = {
    "knowledge_search": "retrieval",
    "execute_ops": "ops_dispatch",
}

DEFAULT_MAX_ATTEMPTS = 3


class AgentLoopStage:
    """入参 TurnContext，出参 StageOutcome；模型只产出 JSON，分流由代码决定。"""

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 validator: DecisionValidator | None = None,
                 harness: OpValidationHarness | None = None,
                 history_source: Any = None,
                 max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 schema: dict | None = None,
                 system_prompt: str | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.builder = builder or ContextBuilder()
        self.validator = validator or DecisionValidator.from_config()
        self.harness = harness if harness is not None else OpValidationHarness()
        missing = [op for op in self.validator.allowed_ops
                   if not self.harness.has(op)]
        if missing:
            raise ValueError("以下 ops 缺少校验器：%s" % ", ".join(missing))
        self.history_source = (history_source if history_source is not None
                               else session_store)
        self.max_attempts = max(1, int(max_attempts))
        self.schema = (schema if schema is not None
                       else build_main_decision_schema(self.validator.allowed_ops))
        self.spec = PhaseSpec(
            phase="main",
            system=(system_prompt if system_prompt is not None
                    else _default_system_prompt()),
            schema=self.schema,
            max_turns=1,
            tools=[],
            invalid_retries=0,
        )

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        loop = LoopContext(
            session_id=ctx.session_id,
            turn_index=ctx.turn_index,
            budgets={"max_attempts": self.max_attempts},
            trace_anchor=trace_store.turn_anchor(),
        )
        try:
            return self._run_attempts(ctx, loop)
        finally:
            loop.clear()

    def _run_attempts(self, ctx: TurnContext, loop: LoopContext) -> StageOutcome:
        phase = self.builder.build(
            ctx, loop, self.spec, history_source=self.history_source)
        loop.messages = list(phase.messages)
        trace_store.set_context(phase.summary)
        provider_spec = phase.provider_spec(self.spec)

        accepted_decision: dict | None = None
        accepted_validation: ValidationResult | None = None
        last_errors: list[str] = []
        stop_reason = "max_attempts"
        last_attempt_status = "invalid_state"
        last_model = ""
        llm_seq = 0

        for attempt in range(1, self.max_attempts + 1):
            outcome = self.provider.run(
                provider_spec, loop.messages, loop_context=loop)
            raw_text = outcome.text or ""
            if outcome.model:
                last_model = outcome.model

            if outcome.aborted:
                last_errors = ["aborted"]
                stop_reason = "aborted"
                self._record_attempt(loop, attempt, False, last_errors,
                                     None, "aborted")
                llm_seq = self._emit_llm_calls(outcome, llm_seq, "aborted",
                                               last_errors)
                logger.warning("[AgentLoop] attempt=%d/%d aborted",
                               attempt, self.max_attempts)
                break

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

            parsed = parse_json_object(raw_text)
            trial_state = None
            details: list[str] = []
            non_retryable = False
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
                        check = None
                        ops = (parsed.get("ops")
                               if isinstance(parsed.get("ops"), dict) else None)
                        if (validation.state in ("knowledge_search", "execute_ops")
                                and ops is not None):
                            op_name = str(ops.get("name") or "")
                            op_args = (ops.get("args")
                                       if isinstance(ops.get("args"), dict) else {})
                            check = self.harness.validate(op_name, op_args, ctx)
                        if check is None or check.ok:
                            if check is not None and isinstance(parsed.get("ops"), dict):
                                parsed["ops"]["args"] = dict(
                                    check.normalized_args or {})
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
                        status = "invalid_args"
                        last_errors = ([i.code for i in check.issues]
                                       or ["invalid_args"])
                        details = [i.message for i in check.issues if i.message]
                        non_retryable = not check.retryable
                    else:
                        status = "invalid_state"
                        last_errors = list(validation.errors or ["invalid_state"])

            last_attempt_status = status
            self._record_attempt(loop, attempt, False, last_errors,
                                 trial_state, status)
            llm_seq = self._emit_llm_calls(outcome, llm_seq, status, last_errors)
            detail_text = "；".join(details)[:200] if details else ""
            logger.warning(
                "[AgentLoop] attempt=%d/%d validation failed: %s (%s%s)",
                attempt, self.max_attempts, status,
                ", ".join(last_errors)[:200],
                (" | " + detail_text) if detail_text else "")
            if non_retryable:
                stop_reason = "validation_error"
                break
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
        trace_store.note_behavior("fallback_refuse", {
            "reason": refuse_reason,
            "stop_reason": stop_reason,
        })
        logger.warning(
            "[AgentLoop] refused by fallback: reason=%s stop=%s errors=%s",
            refuse_reason, stop_reason, ", ".join(last_errors)[:200])
        return Finish(text=REFUSE_REPLY)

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
            "phase": "main",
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
            "phase": "main",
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

    def _route_accepted(self, ctx: TurnContext, state: str) -> StageOutcome:
        if state == "safety_stop":
            trace_store.route("safety", hit=True, source="llm")
            trace_store.note_behavior("stop_use_safety")
            return Finish(text=SAFETY_STOP_REPLY.format(
                hotline=AFTERSALES_HOTLINE))

        if state == "chitchat":
            answer = ctx.direct_answer if isinstance(ctx.direct_answer, dict) else {}
            text = ctx.apply_prefix(str(answer.get("text") or ""))
            trace_store.note_behavior("chitchat")
            return Finish(text=text)

        if state == "refuse":
            trace_store.note_behavior("refuse_offtopic")
            return Finish(text=ctx.apply_prefix(REFUSE_REPLY))

        if state == "knowledge_search":
            ops = ctx.ops if isinstance(ctx.ops, dict) else {}
            args = ops.get("args") if isinstance(ops.get("args"), dict) else {}
            trace_store.route_ops({
                "source": "llm",
                "op": "knowledge_search",
                "args": args,
                "validation": dict(ctx.validation),
                "reason": {"selection": "llm_selected"},
            })
            return Continue(handoff=Handoff(
                target=HANDOFF_TARGETS["knowledge_search"],
                query=str(args.get("query") or ctx.query_text),
                domain=str(args.get("domain") or ""),
            ))

        if state == "execute_ops":
            ops = ctx.ops if isinstance(ctx.ops, dict) else {}
            trace_store.route_ops({
                "source": "llm",
                "op": ops.get("name"),
                "args": ops.get("args") if isinstance(ops.get("args"), dict) else {},
                "validation": dict(ctx.validation),
                "reason": {"selection": "llm_selected"},
            })
            return Continue(handoff=Handoff(
                target=HANDOFF_TARGETS["execute_ops"],
                query=ctx.query_text,
            ))

        return Finish(text=REFUSE_REPLY)
