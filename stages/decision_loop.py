"""主 DecisionLoop Stage：含 MainDecision schema、互斥状态机校验与独立模型决策循环。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from common.config import require_config_value, require_loop_value
from common.decision_contract import (
    EMOTION_REASONS,
    MAIN_DOMAIN_REASONS,
    OPS_REASONS,
    REWRITE_REASONS,
    SAFETY_REASONS,
)
from common.json_schema import schema_json, validate_schema
from common.logging import get_logger
from common.prompts import (
    load_prompt,
    render_text,
    render_with_resolvers,
)
from common.word_dict import AFTERSALES_HOTLINE, REFUSE_REPLY, SAFETY_STOP_REPLY
from context import store as session_store
from context.builder import ContextBudget, make_history
from context.loop_context import LoopContext, LoopResult
from context.stage_context import StageContext
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import CallSpec, LoopOutcome
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
from stages.loop_helpers import call_model_once, emit_llm_calls, fail_lc
from trace import store as trace_store

logger = get_logger("stages.decision_loop")

DOMAINS = ("robot", "chitchat", "offtopic", "ambiguous")
STATES = ("safety_stop", "chitchat", "refuse", "execute_ops", "invalid")


@dataclass
class ValidationResult:
    ok: bool
    state: str
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "state": self.state, "errors": list(self.errors)}


REASON_ENUMS = (
    ("domain", MAIN_DOMAIN_REASONS),
    ("safety", SAFETY_REASONS),
    ("rewrite", REWRITE_REASONS),
    ("ops", OPS_REASONS),
    ("emotion", EMOTION_REASONS),
)


def render_reason_enums() -> str:
    """生成主决策 prompt 的 reason 枚举段，唯一来源是 common/decision_contract 闭集。"""
    return "\n".join(
        "  - reason.%s：%s" % (key, " / ".join(values))
        for key, values in REASON_ENUMS
    )


def _configured_allowed_ops() -> tuple[str, ...]:
    configured = require_config_value("decision", "allowed_ops")
    if not isinstance(configured, (list, tuple)) or not configured:
        raise ValueError("config/agent.yaml 的 decision.allowed_ops 必须是非空列表")
    ops = tuple(str(x).strip() for x in configured if str(x).strip())
    if not ops:
        raise ValueError("config/agent.yaml 的 decision.allowed_ops 不能为空")
    return ops


def build_main_decision_schema(allowed_ops=None) -> dict:
    """完整的 MainDecision JSON schema；ops 闭集跟随 decision 配置。"""
    ops = list(allowed_ops if allowed_ops is not None else _configured_allowed_ops())
    return {
        "type": "object",
        "required": [
            "schema_version", "domain", "safety", "rewrite",
            "ops", "answer", "emotion", "confidence", "reason",
        ],
        "properties": {
            "schema_version": {"type": "integer", "enum": [1]},
            "domain": {"type": "string", "enum": list(DOMAINS)},
            "safety": {
                "type": "object",
                "required": ["level", "labels"],
                "properties": {
                    "level": {"type": "string", "enum": ["none", "stop"]},
                    "labels": {"type": "array", "items": {"type": "string"}},
                },
            },
            "rewrite": {
                "type": "object",
                "required": ["text", "changed"],
                "properties": {
                    "text": {"type": "string"},
                    "changed": {"type": "boolean"},
                },
            },
            "session_title": {
                "type": ["string", "null"],
            },
            "ops": {
                "type": ["object", "null"],
                "required": ["name"],
                "properties": {
                    "name": {"type": "string", "enum": ops},
                },
            },
            "answer": {
                "type": ["object", "null"],
                "required": ["text"],
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
            "emotion": {"type": "string", "enum": ["good", "bad"]},
            "confidence": {
                "type": "object",
                "properties": {
                    "domain": {"type": ["number", "null"]},
                    "safety": {"type": ["number", "null"]},
                    "ops": {"type": ["number", "null"]},
                },
            },
            "reason": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string",
                               "enum": list(MAIN_DOMAIN_REASONS)},
                    "safety": {"type": "string", "enum": list(SAFETY_REASONS)},
                    "rewrite": {"type": "string", "enum": list(REWRITE_REASONS)},
                    "ops": {"type": "string", "enum": list(OPS_REASONS)},
                    "emotion": {"type": "string", "enum": list(EMOTION_REASONS)},
                },
            },
        },
    }


class DecisionValidator:
    """按 MainDecision 互斥状态机校验模型输出，返回 ValidationResult。"""

    def __init__(self, allowed_ops: tuple[str, ...] | list[str] | None = None):
        self.allowed_ops = (tuple(allowed_ops) if allowed_ops is not None
                            else _configured_allowed_ops())

    @classmethod
    def from_config(cls) -> "DecisionValidator":
        return cls(allowed_ops=_configured_allowed_ops())

    def validate(self, obj: dict) -> ValidationResult:
        """纯状态机互斥校验：前置单字段结构与枚举已由 validate_schema 完成。"""
        errors: list[str] = []

        def add(code: str) -> None:
            if code not in errors:
                errors.append(code)

        safety = obj["safety"]
        if safety["level"] == "stop":
            if obj.get("ops") is not None or obj.get("answer") is not None:
                add("safety_priority")
            return ValidationResult(not errors, "safety_stop", errors)

        domain = obj["domain"]
        ops = obj.get("ops")
        answer = obj.get("answer")

        if domain == "chitchat":
            if ops is not None:
                add("state_conflict")
            if answer is None or not str(answer.get("text") or "").strip():
                add("missing_answer")
            state = "chitchat"
        elif domain in ("offtopic", "ambiguous"):
            if ops is not None or answer is not None:
                add("state_conflict")
            state = "refuse"
        elif domain == "robot":
            if ops is None:
                add("missing_ops")
                op_name = None
            else:
                op_name = ops.get("name")
                if not op_name:
                    add("missing_ops")
                elif op_name not in self.allowed_ops:
                    add("unknown_op")
            if answer is not None:
                add("answer_ops_conflict")
            state = ("execute_ops"
                     if isinstance(op_name, str) and op_name in self.allowed_ops
                     else "invalid")
        else:
            add("state_conflict")
            state = "invalid"

        if errors:
            state = "invalid"
        return ValidationResult(not errors, state, errors)


DEFAULT_MAIN_SYSTEM_PROMPT = (
    "你是扫地机器人客服的主决策助手。读取最近对话与当前 query，输出一个 MainDecision JSON；"
    "只输出 JSON 对象，不要解释或代码块。\n\n"
    "可用的 ops.name：\n$tool_menu\n\n"
    "reason 枚举：\n$reason_enums\n\n"
    "输出格式 schema：\n$schema"
)

DEFAULT_MAIN_USER_PROMPT = (
    "## 当前输入\n原始 query：$raw_query\n\n"
    "$session_title_instruction\n\n"
    "## 历史会话\n$history"
)


def _default_system_prompt(allowed_ops=None, schema: dict | None = None) -> str:
    template = load_prompt("main_decision_system", DEFAULT_MAIN_SYSTEM_PROMPT)
    if allowed_ops is None:
        return template
    from service import render_tool_menu

    active_schema = (schema if schema is not None
                     else build_main_decision_schema(allowed_ops))
    return render_text("main_decision_system", template, {
        "tool_menu": render_tool_menu(allowed_ops),
        "reason_enums": render_reason_enums(),
        "schema": schema_json(active_schema),
    })


class DecisionLoopStage:
    """入参 TurnContext，出参 StageOutcome；模型只产出 JSON，分流由代码决定。"""

    stage_id = "decision_loop"
    trace_node = "stage.decision_loop"

    def __init__(self, *, provider: Any = None,
                 budget: ContextBudget | None = None,
                 validator: DecisionValidator | None = None,
                 history_source: Any = None,
                 max_attempts: int | None = None,
                 schema: dict | None = None,
                 system_prompt: str | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.budget = budget
        self.history_source = (history_source if history_source is not None
                               else session_store)
        self.validator = validator or DecisionValidator.from_config()
        from service import bootstrap_services
        bootstrap_services(self.validator.allowed_ops)
        if max_attempts is None:
            max_attempts = require_loop_value("decision_max_attempts")
        self.max_attempts = max(1, int(max_attempts))
        self.schema = (schema if schema is not None
                       else build_main_decision_schema(self.validator.allowed_ops))
        self._custom_system_prompt = system_prompt

    def _make_tools(self) -> str:
        from service import render_tool_menu

        return render_tool_menu(self.validator.allowed_ops)

    def render_stage_prompt(self, ctx: TurnContext) -> tuple[str, str, dict]:
        if self._custom_system_prompt is not None:
            system_text = self._custom_system_prompt
        else:
            sys_template = load_prompt(
                "main_decision_system", DEFAULT_MAIN_SYSTEM_PROMPT)
            system_text = render_with_resolvers("main_decision_system", sys_template, (
                ("tool_menu", self._make_tools),
                ("reason_enums", render_reason_enums),
                ("schema", lambda: schema_json(self.schema)),
            ))

        history_meta = {"history_msgs": 0, "truncated": False}

        def _resolve_history() -> str:
            text, meta = make_history(
                ctx, history_source=self.history_source, budget=self.budget)
            history_meta.update(meta)
            return text

        user_template = load_prompt(
            "main_decision_user", DEFAULT_MAIN_USER_PROMPT)
        user_text = render_with_resolvers("main_decision_user", user_template, (
            ("history", _resolve_history),
            ("raw_query", lambda: ctx.raw_query),
            ("session_title_instruction",
             lambda: self._session_title_instruction(ctx)),
        ))
        return system_text, user_text, history_meta

    @staticmethod
    def _session_title_instruction(ctx: TurnContext) -> str:
        if bool(getattr(ctx, "need_session_title", False)):
            return (
                "## 会话标题\n"
                "本次是会话首轮且尚无标题：请根据当前用户输入（可结合历史）"
                "在 MainDecision JSON 中额外输出 session_title 字段，"
                "为 6~10 个中文字符的简短标题，不要包含引号、书名号、序号或标点符号。"
            )
        return "## 会话标题\n本会话已有标题或无需生成：session_title 可省略或输出 null。"

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        stop_check = getattr(ctx, "stop_check", None)
        budgets = {"max_attempts": self.max_attempts}
        system_text, user_text, history_meta = self.render_stage_prompt(ctx)
        with StageContext(stage=self.stage_id, turn_ctx=ctx,
                          budgets=budgets) as sc:
            sc.set_context(
                system=system_text,
                user_prompt=user_text,
                history_meta=history_meta,
                budget=self.budget,
            )
            call_spec = sc.call_spec()

            with sc.open_loop(budgets=budgets) as lc:
                self._run_loop(sc, lc, call_spec, stop_check=stop_check,
                               query=ctx.raw_query)

            loop_result = sc.loop_result
            if loop_result is None:
                raise RuntimeError("DecisionLoopStage 未生成 LoopResult")

            if loop_result.aborted:
                self._write_aborted_trace(loop_result)
                raise TurnStopped()

            artifacts = loop_result.artifacts
            if loop_result.ok:
                ctx.apply_decision(
                    artifacts.get("decision"), artifacts.get("validation"))
                self._write_success_trace(ctx, loop_result)
                return self._to_success_outcome(ctx)

            if artifacts.get("validation"):
                ctx.validation = dict(artifacts["validation"])
            ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
            self._write_failure_trace(loop_result)
            return Continue(handoff=Handoff(target="generation"))

    def _run_loop(self, sc: Any, lc: LoopContext, call_spec: CallSpec, *,
                  stop_check: Callable[[], bool] | None,
                  query: str = "") -> None:

        for attempt in range(1, self.max_attempts + 1):
            lc.budgets["current_turn"] = attempt
            if callable(stop_check) and stop_check():
                self._mark_aborted(lc, attempt, None)
                return

            outcome, fail_code = call_model_once(
                self.provider, sc, lc, call_spec,
                stage=self.stage_id, attempt=attempt, query=query,
                stop_check=stop_check,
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
                lc.artifacts["decision"] = parsed
                lc.artifacts["validation"] = validation.to_dict()
                lc.stop_reason = "sufficient"
                selected_op = ""
                if validation.state == "execute_ops":
                    ops_obj = parsed.get("ops") if isinstance(parsed, dict) else None
                    if isinstance(ops_obj, dict):
                        selected_op = str(ops_obj.get("name") or "").strip()
                suffix = " op=%s" % selected_op if selected_op else ""
                logger.info(
                    "[DecisionLoop] attempt=%d/%d accepted state=%s%s",
                    attempt, self.max_attempts, validation.state, suffix)
                return

            self._record_attempt(
                lc, attempt, False, errors,
                validation.state if validation is not None else None, status)
            lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, status, errors)
            trace_store.event(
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

    def _validate_output(self, raw_text: str):
        parsed = parse_json_object(raw_text, self.schema)
        if not isinstance(parsed, dict):
            return False, "invalid_json", ["invalid_json"], None, None
        schema_errors = validate_schema(parsed, self.schema)
        if schema_errors:
            return False, "invalid_schema", list(schema_errors), None, None
        # Decision Stage Validator 只校验输出决策的互斥状态与逻辑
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
        validation = loop_result.artifacts.get("validation") or {}
        errors = validation.get("errors") or (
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

        if state == "execute_ops":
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
