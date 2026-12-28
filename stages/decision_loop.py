"""主 DecisionLoop Stage：基于 SC -> LC -> SC 的独立模型决策与校验/修复循环。"""
from __future__ import annotations

from typing import Any, Callable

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
from context.lifecycle import stage_context
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, LoopResult, LoopSpec
from provider.validation import validate_schema
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
from stages.loop_helpers import call_model_once, emit_llm_calls, fail_lc
from trace import sidecar
from trace import store as trace_store

logger = get_logger("stages.decision_loop")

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


DEFAULT_MAX_ATTEMPTS = 3


class DecisionLoopStage:
    """入参 TurnContext，出参 StageOutcome；模型只产出 JSON，分流由代码决定。"""

    stage_name = "decision_loop"

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 validator: DecisionValidator | None = None,
                 history_source: Any = None,
                 max_attempts: int | None = None,
                 schema: dict | None = None,
                 system_prompt: str | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.builder = builder or ContextBuilder()
        self.history_source = (history_source if history_source is not None
                               else session_store)
        self.validator = validator or DecisionValidator.from_config()
        from service import bootstrap_services
        bootstrap_services(self.validator.allowed_ops)
        if max_attempts is None:
            loop_cfg = get_loop_config()
            max_attempts = loop_cfg.get(
                "decision_max_attempts",
                loop_cfg.get("agent_max_attempts", DEFAULT_MAX_ATTEMPTS),
            )
        self.max_attempts = max(1, int(max_attempts))
        self.schema = (schema if schema is not None
                       else build_main_decision_schema(self.validator.allowed_ops))
        self.spec = LoopSpec(
            stage="decision_loop",
            system=(system_prompt if system_prompt is not None
                    else _default_system_prompt(self.validator.allowed_ops)),
            schema=self.schema,
            max_turns=1,
            tools=[],
            invalid_retries=0,
        )

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        stop_check = getattr(ctx, "stop_check", None)
        budgets = {"max_attempts": self.max_attempts}
        with stage_context(ctx, stage=self.stage_name, budgets=budgets) as sc:
            sc.prepare_prompt(
                self.builder, ctx, self.spec, history_source=self.history_source)
            provider_spec = sc.provider_spec(self.spec)

            with sc.open_loop(budgets=budgets) as lc:
                self._run_loop(sc, lc, provider_spec, stop_check=stop_check)

            loop_result = sc.loop_result
            if loop_result is None:
                raise RuntimeError("DecisionLoopStage 未生成 LoopResult")

            if loop_result.aborted:
                self._write_aborted_trace(loop_result)
                raise TurnStopped()

            if loop_result.ok:
                ctx.apply_decision(loop_result.decision, loop_result.validation)
                self._write_success_trace(ctx, loop_result)
                return self._to_success_outcome(ctx)

            if loop_result.validation:
                ctx.validation = dict(loop_result.validation)
            ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
            self._write_failure_trace(loop_result)
            return Continue(handoff=Handoff(target="generation"))

    def _run_loop(self, sc: Any, lc: LoopContext, provider_spec: LoopSpec, *,
                  stop_check: Callable[[], bool] | None) -> None:
        last_status = "invalid_state"
        last_errors: list[str] = []

        for attempt in range(1, self.max_attempts + 1):
            lc.budgets["current_turn"] = attempt
            if callable(stop_check) and stop_check():
                self._mark_aborted(lc, attempt, None)
                return

            outcome, fail_code = call_model_once(
                self.provider, sc, lc, provider_spec,
                stage=self.stage_name, attempt=attempt, stop_check=stop_check,
            )
            if fail_code == "aborted":
                self._mark_aborted(lc, attempt, outcome)
                return
            if fail_code is not None:
                self._mark_provider_error(lc, attempt, outcome, fail_code)
                return

            raw_text = (outcome.text or "") if outcome else ""
            ok, status, errors, parsed, validation = self._validate_output(raw_text)
            if ok:
                self._record_attempt(
                    lc, attempt, True, [], validation.state, "ok")
                lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
                lc.decision = parsed
                lc.validation = validation.to_dict()
                lc.stop_reason = "sufficient"
                logger.info(
                    "[DecisionLoop] attempt=%d/%d accepted state=%s",
                    attempt, self.max_attempts, validation.state)
                return

            last_status = status
            last_errors = errors
            self._record_attempt(
                lc, attempt, False, errors,
                validation.state if validation is not None else None, status)
            lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, status, errors)
            sidecar.event(
                "attempt", stage="decision_loop", attempt=attempt,
                status=status, errors=errors[:4],
            )
            logger.warning(
                "[DecisionLoop] attempt=%d/%d validation failed: %s (%s)",
                attempt, self.max_attempts, status, ", ".join(errors)[:200])

            if attempt >= self.max_attempts:
                fail_lc(
                    lc, "max_attempts",
                    refuse_reason=status,
                    error=errors[0] if errors else "max_attempts",
                    validation={
                        "ok": False, "state": "invalid", "errors": list(errors),
                    },
                )
                return

            if raw_text:
                lc.messages.append(assistant_message(raw_text))
            lc.messages.append(user_message(
                self._invalid_feedback(status, errors, attempt)))

        fail_lc(
            lc, "max_attempts",
            refuse_reason=last_status,
            error=last_errors[0] if last_errors else "max_attempts",
        )

    def _validate_output(self, raw_text: str):
        parsed = parse_json_object(raw_text, self.schema)
        if not isinstance(parsed, dict):
            return False, "invalid_json", ["invalid_json"], None, None
        schema_errors = validate_schema(parsed, self.schema)
        if schema_errors:
            return False, "invalid_schema", list(schema_errors), None, None
        validation = self.validator.validate(parsed)
        if validation.state != "invalid":
            return True, "ok", [], parsed, validation
        return (False, "invalid_state",
                list(validation.errors or ["invalid_state"]), None, validation)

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

    @staticmethod
    def _invalid_feedback(status: str, errors: list[str], attempt: int) -> str:
        text = ", ".join(str(e) for e in (errors or ["unknown"])[:8])[:400]
        return (
            "[校验反馈] 上一次输出未通过校验（%s，第 %d 次尝试），错误：%s。"
            "请重新只输出一个满足 schema 和互斥状态规则的 JSON 对象，"
            "不要解释或代码块。"
        ) % (status, attempt, text)

    def _mark_aborted(self, lc: LoopContext, attempt: int,
                      outcome: LoopOutcome | None) -> None:
        self._record_attempt(lc, attempt, False, ["aborted"], None, "aborted")
        lc.llm_seq = emit_llm_calls(
            outcome, lc.llm_seq, "aborted", ["aborted"])
        lc.stop_reason = "aborted"
        lc.aborted = True
        lc.error = "aborted"
        logger.warning("[DecisionLoop] attempt=%d/%d aborted",
                       attempt, self.max_attempts)

    def _mark_provider_error(self, lc: LoopContext, attempt: int,
                             outcome: LoopOutcome | None, code: str) -> None:
        self._record_attempt(lc, attempt, False, [code], None, "provider_error")
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "error", [code])
        fail_lc(
            lc, code, refuse_reason=code, error=code,
            validation={"ok": False, "state": "invalid", "errors": [code]},
        )
        logger.warning("[DecisionLoop] attempt=%d/%d provider error: %s",
                       attempt, self.max_attempts, code)

    def _write_aborted_trace(self, loop_result: LoopResult) -> None:
        trace_store.decision_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "decision_loop",
            "max_attempts": self.max_attempts,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "aborted",
            "state": "invalid",
            "errors": [],
        })
        trace_store.node(
            "decision_loop.decision", kind="decision", status="degraded",
            out={"state": "aborted", "attempts": len(loop_result.attempts)})

    def _write_success_trace(self, ctx: TurnContext,
                             loop_result: LoopResult) -> None:
        state = str((ctx.validation or {}).get("state") or "")
        understanding = (ctx.understanding
                         if isinstance(ctx.understanding, dict) else {})
        safety = understanding.get("safety")
        rewrite = understanding.get("rewrite")
        ops = ctx.ops if isinstance(ctx.ops, dict) else {}
        trace_store.set_understanding({
            "source": "decision_loop",
            "domain": understanding.get("domain"),
            "safety": safety.get("level") if isinstance(safety, dict) else None,
            "emotion": understanding.get("emotion"),
            "rewrite_changed": (bool(rewrite.get("changed"))
                                if isinstance(rewrite, dict) else False),
            "ops": ops.get("name"),
            "reason": (understanding.get("reason")
                       if isinstance(understanding.get("reason"), dict) else {}),
        })
        trace_store.decision_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "decision_loop",
            "max_attempts": self.max_attempts,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "sufficient",
            "state": state,
            "errors": [],
        })
        trace_store.node(
            "decision_loop.decision", kind="decision", status="ok",
            out={"state": state, "attempts": len(loop_result.attempts)})

    def _write_failure_trace(self, loop_result: LoopResult) -> None:
        stop_reason = loop_result.stop_reason or "invalid_state"
        refuse_reason = loop_result.refuse_reason or stop_reason
        errors = (loop_result.validation or {}).get("errors") or (
            [loop_result.error] if loop_result.error else [])
        clean_errors = [str(e)[:200] for e in errors[:8]]
        trace_store.decision_loop({
            "provider": "loop",
            "model": loop_result.last_model,
            "stage": "decision_loop",
            "max_attempts": self.max_attempts,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": stop_reason,
            "state": "invalid",
            "errors": clean_errors,
            "fallback": "refuse",
            "refuse_reason": refuse_reason,
        })
        trace_store.node(
            "decision_loop.decision", kind="decision", status="degraded",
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
        logger.warning(
            "[DecisionLoop] refused by fallback: reason=%s stop=%s errors=%s",
            refuse_reason, stop_reason, ", ".join(clean_errors)[:200])

    @staticmethod
    def _handoff_generation(ctx: TurnContext, text: str,
                            citations: list | None = None) -> StageOutcome:
        ctx.direct_answer = {
            "text": text or "",
            "citations": list(citations or []),
        }
        return Continue(handoff=Handoff(target="generation"))

    def _to_success_outcome(self, ctx: TurnContext) -> StageOutcome:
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
            return Continue(handoff=Handoff(target="ops_loop"))

        return self._handoff_generation(ctx, REFUSE_REPLY)
