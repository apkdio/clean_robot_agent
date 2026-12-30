"""Ops Loop Stage：基于 SC -> LC -> SC 骨架的工具参数/observation 循环。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from common.config import require_loop_value
from common.json_schema import schema_json, validate_schema
from common.logging import get_logger
from common.prompts import (
    load_prompt,
    render_text,
    render_with_resolvers,
)
from common.word_dict import REFUSE_REPLY
from context import store as session_store
from context.builder import ContextBudget, append_message, last_assistant_text, make_history
from context.loop_context import LoopContext, LoopResult
from context.stage_context import StageContext
from context.turn_context import TurnContext
from ops import ExecutorRegistry, OpError, OpReply
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import CallSpec, LoopOutcome
from service import bootstrap_services, get_service_spec
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
from stages.loop_helpers import call_model_once, emit_llm_calls, fail_lc
from trace import store as trace_store
from trace.schema import BEHAVIOR_BY_TAG

logger = get_logger("stages.ops_loop")

UNTRUSTED_BEGIN = "<<<UNTRUSTED_EXTERNAL_DATA>>>"
UNTRUSTED_END = "<<<END_UNTRUSTED_EXTERNAL_DATA>>>"
_ERROR_DETAIL_KEYS = (
    "raw_city", "city", "field", "value", "expected", "allowed",
    "options", "query", "domain", "reason",
)


def _shrink_json_strings(value: Any, max_len: int) -> Any:
    if isinstance(value, dict):
        return {k: _shrink_json_strings(v, max_len) for k, v in value.items()}
    if isinstance(value, list):
        return [_shrink_json_strings(v, max_len) for v in value]
    if isinstance(value, str) and len(value) > max_len:
        return value[:max_len] + "…"
    return value


@dataclass(frozen=True)
class ReadOnlyTurnView:
    """传给 executor 的只读 TurnContext 视图，防止在 Loop 中途原位污染 TC。"""

    session_id: str = ""
    turn_index: int | None = None
    raw_query: str = ""
    effective_query: str = ""
    understanding: dict = field(default_factory=dict)
    ops: dict | None = None
    exec_step: int = 0
    stage_facts: dict = field(default_factory=dict)
    previous_assistant_text: str = ""
    tracer: Any = field(default=None, repr=False, compare=False)

    @property
    def query_text(self) -> str:
        return self.effective_query or self.raw_query

    @classmethod
    def from_turn(cls, ctx: TurnContext, *,
                  exec_step: int = 0,
                  history_source: Any = None,
                  tracer: Any = None) -> "ReadOnlyTurnView":
        understanding = (dict(ctx.understanding)
                         if isinstance(ctx.understanding, dict) else {})
        ops = dict(ctx.ops) if isinstance(ctx.ops, dict) else None
        step = max(0, int(exec_step))
        explicit_prev = getattr(ctx, "previous_assistant_text", None)
        if explicit_prev is not None:
            prev_text = str(explicit_prev)
        else:
            prev_text = last_assistant_text(history_source, ctx)
        return cls(
            session_id=str(getattr(ctx, "session_id", "") or ""),
            turn_index=getattr(ctx, "turn_index", None),
            raw_query=str(getattr(ctx, "raw_query", "") or ""),
            effective_query=str(getattr(ctx, "effective_query", "") or ""),
            understanding=understanding,
            ops=ops,
            exec_step=step,
            stage_facts={"knowledge_search_step": max(0, step - 1)},
            previous_assistant_text=prev_text,
            tracer=tracer,
        )


def _truncate_observation(text: str, max_chars: int) -> str:
    """按预算结构化截断工具 observation；JSON 结果保持可解析。"""
    text = str(text or "")
    limit = int(max_chars)
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    try:
        data = json.loads(text)
    except (ValueError, TypeError):
        keep = max(0, limit - 1)
        return text[:keep] + "…" if keep else text[:limit]

    if isinstance(data, dict):
        data = dict(data)
        data["observation_truncated"] = True
    elif isinstance(data, list):
        data = list(data)

    def encoded(obj):
        return json.dumps(obj, ensure_ascii=False, default=str)

    max_len = max(24, limit)
    while len(encoded(data)) > limit:
        if isinstance(data, dict) and isinstance(data.get("usable"), list) and data["usable"]:
            data["usable"] = data["usable"][:-1]
            continue
        if max_len > 24:
            max_len = max(24, max_len // 2)
            data = _shrink_json_strings(data, max_len)
            continue
        minimal = {"ok": False, "error": "observation_truncated"}
        text_min = encoded(minimal)
        return text_min if len(text_min) <= limit else "{}"[:limit]
    return encoded(data)


def _wrap_untrusted(text: str) -> str:
    return "%s\n%s\n%s" % (UNTRUSTED_BEGIN, text, UNTRUSTED_END)


def _safe_error_details(details: Any) -> dict:
    if not isinstance(details, dict):
        return {}
    out: dict[str, Any] = {}
    for key in _ERROR_DETAIL_KEYS:
        if key not in details:
            continue
        value = details[key]
        if isinstance(value, str):
            out[key] = value[:200]
        elif value is None or isinstance(value, (bool, int, float)):
            out[key] = value
        elif isinstance(value, (list, tuple)):
            out[key] = [str(v)[:80] for v in list(value)[:8]]
    return out


def _format_error_details(details: Any) -> str:
    safe = _safe_error_details(details)
    if not safe:
        return ""
    return json.dumps(safe, ensure_ascii=False, default=str)


OPS_LOOP_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": ["string", "null"]},
        "args": {"type": ["object", "null"]},
    },
}

DEFAULT_OPS_SYSTEM_PROMPT = """你是扫地机器人客服的 Ops Loop，主决策已经选定了要执行的工具：$op_name。
请根据用户问题、对话历史、工具参数规范和工具 observation 决定下一步，只输出一个 JSON 对象。
## 已选工具技能
$tool_skill
## 轮次约束
最多 $max_turns 轮模型输出；最后一轮不要继续调用工具，应直接输出 answer。
## 输出 Schema
$schema"""

DEFAULT_OPS_USER_PROMPT = (
    "## 当前输入\n原始 query：$raw_query\n"
    "标准问（effective_query）：$effective_query\n"
    "已选工具：$op_name\n\n"
    "## 历史会话\n$history"
)


def build_ops_loop_system_prompt(op_name: str, tool_skill: str,
                                 max_turns: int,
                                 schema: dict | None = None) -> str:
    template = load_prompt("ops_loop_system", DEFAULT_OPS_SYSTEM_PROMPT)
    return render_text("ops_loop_system", template, {
        "op_name": op_name,
        "tool_skill": (tool_skill or "").strip(),
        "max_turns": int(max_turns),
        "schema": schema_json(schema or OPS_LOOP_OUTPUT_SCHEMA),
    })


def last_error_code(attempt_log: list[dict]) -> str | None:
    for item in reversed(attempt_log):
        if item.get("status") == "op_error":
            errs = item.get("errors") or []
            if errs:
                return str(errs[0])
    return None


class OpsLoopStage:
    """按 ctx.ops.name 懒加载服务提示词/schema，通过 SC -> LC -> SC 循环执行工具。"""

    stage_id = "ops_loop"
    trace_node = "stage.ops_loop"

    def __init__(self, *, provider: Any = None,
                 budget: ContextBudget | None = None,
                 registry: ExecutorRegistry | None = None,
                 history_source: Any = None,
                 message_sink: Any = None,
                 max_turns: int | None = None,
                 schema: dict | None = None,
                 max_observation_chars: int | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.budget = budget
        self.history_source = (history_source if history_source is not None
                               else session_store)
        self.message_sink = (message_sink if message_sink is not None
                             else self.history_source)
        if registry is None:
            bootstrap_services()
            self.registry = ExecutorRegistry()
        else:
            self.registry = registry
        if max_turns is None:
            max_turns = require_loop_value("ops_max_turns")
        self.max_turns = max(1, int(max_turns))
        if max_observation_chars is None:
            max_observation_chars = require_loop_value("max_observation_chars")
        self.max_observation_chars = max(1, int(max_observation_chars))
        self.schema = schema if schema is not None else OPS_LOOP_OUTPUT_SCHEMA

    @staticmethod
    def _make_tool_detail(service: dict) -> str:
        tool = service.get("tool")
        raw = tool.render() if tool is not None else service.get("prompt") or ""
        return raw.strip()

    def render_stage_prompt(
        self, ctx: TurnContext, op_name: str, service: dict,
    ) -> tuple[str, str, dict]:
        sys_template = load_prompt("ops_loop_system", DEFAULT_OPS_SYSTEM_PROMPT)
        system_text = render_with_resolvers("ops_loop_system", sys_template, (
            ("op_name", lambda: op_name),
            ("tool_skill", lambda: self._make_tool_detail(service)),
            ("max_turns", lambda: self.max_turns),
            ("schema", lambda: schema_json(self.schema)),
        ))

        history_meta = {"history_msgs": 0, "truncated": False}

        def _resolve_history() -> str:
            text, meta = make_history(
                ctx, history_source=self.history_source, budget=self.budget)
            history_meta.update(meta)
            return text

        user_template = load_prompt("ops_loop_user", DEFAULT_OPS_USER_PROMPT)
        user_text = render_with_resolvers("ops_loop_user", user_template, (
            ("history", _resolve_history),
            ("raw_query", lambda: ctx.raw_query),
            ("effective_query", lambda: ctx.effective_query or ctx.raw_query),
            ("op_name", lambda: op_name),
        ))
        return system_text, user_text, history_meta

    def __call__(self, ctx: TurnContext) -> StageOutcome:
        ops = ctx.ops if isinstance(ctx.ops, dict) else {}
        op_name = str(ops.get("name") or "").strip()
        if not op_name:
            return self._fail_pre_loop(
                ctx, op_name, "invalid_state", "validation_error",
                ["missing_ops"], skip_by="missing_ops")
        executor = self.registry.get(op_name)
        if executor is None:
            return self._fail_pre_loop(
                ctx, op_name, "invalid_state", "op_not_recognized",
                ["op_not_recognized"], skip_by="op_not_recognized")

        service = get_service_spec(op_name) or {}
        supports_direct_reply = bool(service.get("supports_direct_reply"))
        stop_check = getattr(ctx, "stop_check", None)
        budgets = {"max_turns": self.max_turns}
        logger.info(
            "[OpsLoop] start op=%s max_turns=%d direct_reply=%s query=%r",
            op_name, self.max_turns, supports_direct_reply,
            str(ctx.raw_query or "")[:60])
        system_prompt, user_prompt, history_meta = self.render_stage_prompt(
            ctx, op_name, service)

        with StageContext(stage=self.stage_id, turn_ctx=ctx,
                          budgets=budgets) as sc:
            sc.set_context(
                system=system_prompt,
                user_prompt=user_prompt,
                history_meta=history_meta,
                budget=self.budget,
            )
            call_spec = sc.call_spec()

            with sc.open_loop(
                budgets=budgets,
                max_observation_chars=self.max_observation_chars,
            ) as lc:
                self._run_loop(
                    ctx, sc, lc, call_spec,
                    op_name=op_name,
                    executor=executor,
                    supports_direct_reply=supports_direct_reply,
                    stop_check=stop_check,
                )

            loop_result = sc.loop_result
            if loop_result is None:
                raise RuntimeError("OpsLoopStage 未生成 LoopResult")

            if loop_result.aborted:
                self._write_aborted_trace(loop_result, self.max_turns, op_name=op_name)
                raise TurnStopped()

            if loop_result.ok:
                self._settle_to_tc(ctx, loop_result)
                self._write_success_trace(ctx, loop_result, self.max_turns, op_name=op_name)
                return Continue(handoff=Handoff(target="generation"))

            ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
            self._write_failure_trace(loop_result, self.max_turns, op_name=op_name)
            return Continue(handoff=Handoff(target="generation"))

    def _fail_pre_loop(self, ctx: TurnContext, op_name: str, stop_reason: str,
                       refuse_reason: str, errors: list[str], *,
                       skip_by: str) -> StageOutcome:
        trace_store.node(
            "ops.exec", kind="action", status="skipped", by=skip_by,
            in_={"op": op_name or "-"},
        )
        result = LoopResult(
            stage="ops_loop",
            ok=False,
            stop_reason=stop_reason,
            error=errors[0] if errors else stop_reason,
            refuse_reason=refuse_reason,
            artifacts={
                "validation": {"ok": False, "state": "ops_loop", "errors": list(errors)},
            },
        )
        ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
        self._write_failure_trace(result, self.max_turns, op_name=op_name)
        return Continue(handoff=Handoff(target="generation"))

    @staticmethod
    def _settle_to_tc(ctx: TurnContext, loop_result: LoopResult) -> None:
        artifacts = loop_result.artifacts
        if artifacts.get("direct_answer") is not None:
            ctx.direct_answer = dict(artifacts["direct_answer"])

    def _run_loop(
        self,
        ctx: TurnContext,
        sc: Any,
        lc: LoopContext,
        call_spec: CallSpec,
        *,
        op_name: str,
        executor: Any,
        supports_direct_reply: bool,
        stop_check: Callable[[], bool] | None,
    ) -> None:
        for attempt in range(1, self.max_turns + 1):
            lc.budgets["current_turn"] = attempt
            if callable(stop_check) and stop_check():
                self._mark_aborted(lc, attempt, None, op_name=op_name)
                return

            outcome, fail_code = call_model_once(
                self.provider, sc, lc, call_spec,
                stage=self.stage_id, attempt=attempt, query=ctx.raw_query,
                op=op_name, stop_check=stop_check,
            )
            if fail_code == "aborted":
                self._mark_aborted(lc, attempt, outcome, op_name=op_name)
                return
            if fail_code is not None:
                self._mark_provider_error(lc, outcome, fail_code)
                return

            raw_text = (outcome.text or "") if outcome else ""
            ok, status, errors, answer_text, args = self._parse_output(raw_text)
            if ok:
                if answer_text is not None:
                    lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
                    lc.attempts.append({
                        "attempt": attempt, "status": "answer", "errors": [],
                    })
                    lc.artifacts["direct_answer"] = {
                        "text": answer_text, "citations": [],
                    }
                    lc.stop_reason = "sufficient"
                    logger.info(
                        "[OpsLoop] op=%s attempt=%d/%d model answer chars=%d",
                        op_name, attempt, self.max_turns, len(answer_text))
                    return

                if not self._execute_args_step(
                    ctx, lc, attempt, outcome, raw_text, args,
                    op_name=op_name, executor=executor,
                    supports_direct_reply=supports_direct_reply,
                    stop_check=stop_check,
                ):
                    return
                continue

            self._record_invalid_attempt(
                lc, attempt, outcome, status, errors, op_name=op_name)
            if attempt >= self.max_turns:
                fail_lc(
                    lc, "max_attempts",
                    refuse_reason=self._compute_refuse_reason(status),
                    error=errors[0] if errors else "max_attempts",
                    validation={
                        "ok": False, "state": "invalid", "errors": list(errors),
                    },
                )
                return
            if raw_text:
                lc.messages.append(assistant_message(raw_text))
            lc.messages.append(user_message(self._invalid_feedback(
                status, errors, attempt, supports_direct_reply)))

    def _parse_output(self, raw_text: str):
        parsed = parse_json_object(raw_text, self.schema)
        if not isinstance(parsed, dict):
            return False, "invalid_json", ["invalid_json"], None, None
        # 真实模型偶尔省略 {answer,args} 包装，直接输出 args 对象；
        # 非空裸对象按 args 处理，由 executor 自己校验参数。
        if "answer" not in parsed and "args" not in parsed and parsed:
            parsed = {"answer": None, "args": parsed}
        schema_errors = validate_schema(parsed, self.schema)
        if schema_errors:
            return False, "invalid_schema", list(schema_errors), None, None

        answer = parsed.get("answer")
        args = parsed.get("args")
        answer_text = answer.strip() if isinstance(answer, str) else ""
        has_answer = bool(answer_text)
        has_args = isinstance(args, dict)
        if has_answer and has_args:
            return False, "invalid_state", ["answer_args_conflict"], None, None
        if not has_answer and not has_args:
            return False, "invalid_state", ["missing_answer_or_args"], None, None
        if has_answer:
            return True, "ok", [], answer_text, None
        return True, "ok", [], None, args

    @staticmethod
    def _record_invalid_attempt(lc: LoopContext, attempt: int,
                                outcome: LoopOutcome | None,
                                status: str, errors: list[str], *,
                                op_name: str) -> None:
        lc.attempts.append({
            "attempt": attempt,
            "status": status,
            "errors": errors,
        })
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, status, errors)
        trace_store.event(
            "attempt", stage="ops_loop", op=op_name, attempt=attempt,
            status=status, errors=errors[:4],
        )
        logger.warning(
            "[OpsLoop] op=%s attempt=%d/%d validation failed: %s (%s)",
            op_name, attempt, lc.budgets.get("max_turns") or 0, status,
            ", ".join(errors)[:200])

    def _invalid_feedback(self, status: str, errors: list[str], attempt: int,
                          supports_direct_reply: bool) -> str:
        return (
            "[格式反馈] 上一次输出未通过 Ops Loop 校验（%s）：%s。"
            "请只输出一个满足 {{answer, args}} schema 的 JSON 对象；"
            "调用工具时 answer 为 null，生成最终回答或追问时 args 为 null。\n\n%s"
        ) % (status, ", ".join(errors)[:300],
             self._turn_progress(attempt + 1, self.max_turns, supports_direct_reply))

    def _execute_args_step(
        self,
        ctx: TurnContext,
        lc: LoopContext,
        attempt: int,
        outcome: LoopOutcome | None,
        raw_text: str,
        args: dict | None,
        *,
        op_name: str,
        executor: Any,
        supports_direct_reply: bool,
        stop_check: Callable[[], bool] | None,
    ) -> bool:
        if executor is None or args is None:
            fail_lc(lc, "invalid_state")
            return False

        lc.artifacts["last_args"] = args
        if attempt >= self.max_turns and not supports_direct_reply:
            self._skip_last_turn_args(lc, attempt, outcome, op_name)
            return False

        if callable(stop_check) and stop_check():
            trace_store.node(
                "ops.exec", kind="action", status="skipped", by="aborted",
                in_={"step": lc.exec_step + 1, "op": op_name},
            )
            self._mark_aborted(lc, attempt, outcome, op_name=op_name)
            return False

        lc.exec_step += 1
        args_summary = json.dumps(args, ensure_ascii=False, default=str)
        if len(args_summary) > 240:
            args_summary = args_summary[:240] + "..."
        logger.info(
            "[OpsLoop] execute tool=%s attempt=%d/%d step=%d args=%s",
            op_name, attempt, self.max_turns, lc.exec_step, args_summary)
        call_id = "call_%s_%s" % (
            ctx.turn_index if ctx.turn_index is not None else 0, lc.exec_step)
        self._append_context(
            ctx, "assistant", "",
            tool_calls=[{"id": call_id, "name": op_name,
                         "arguments": dict(args)}],
        )
        exec_res = self._call_executor_with_span(
            lc, ctx, op_name, executor, args)
        self._append_tool_result(ctx, op_name, call_id, exec_res)

        if callable(stop_check) and stop_check():
            self._mark_aborted(lc, attempt, outcome, op_name=op_name)
            return False

        if isinstance(exec_res, OpReply):
            return self._handle_op_reply(
                lc, attempt, outcome, raw_text, args, exec_res,
                op_name=op_name, supports_direct_reply=supports_direct_reply,
            )
        if isinstance(exec_res, OpError):
            return self._handle_op_error(
                lc, attempt, outcome, raw_text, args, exec_res,
                op_name=op_name, supports_direct_reply=supports_direct_reply,
            )

        bad_type = type(exec_res).__name__
        lc.attempts.append({
            "attempt": attempt, "status": "invalid_result", "errors": [bad_type],
        })
        lc.llm_seq = emit_llm_calls(
            outcome, lc.llm_seq, "degraded", [bad_type])
        fail_lc(lc, "tool_error", error=bad_type)
        return False

    def _skip_last_turn_args(
        self, lc: LoopContext, attempt: int,
        outcome: LoopOutcome | None, op_name: str,
    ) -> None:
        trace_store.node(
            "ops.exec", kind="action", status="skipped", by="last_turn_args",
            in_={"step": lc.exec_step + 1, "op": op_name},
        )
        lc.attempts.append({
            "attempt": attempt,
            "status": "last_turn_args",
            "errors": ["max_attempts"],
        })
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
        logger.warning(
            "[OpsLoop] op=%s attempt=%d/%d last turn returned args; "
            "refusing without executing",
            op_name, attempt, self.max_turns)
        fail_lc(lc, "max_attempts")

    def _handle_op_reply(
        self, lc: LoopContext, attempt: int, outcome: LoopOutcome | None,
        raw_text: str, args: dict, reply: OpReply, *,
        op_name: str, supports_direct_reply: bool,
    ) -> bool:
        self._stage_op_reply(lc, reply, op_name, args)
        if not reply.need_llm:
            lc.attempts.append({
                "attempt": attempt, "status": "direct_reply", "errors": [],
            })
            lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
            lc.artifacts["direct_answer"] = {
                "text": reply.text or "", "citations": [],
            }
            lc.artifacts["direct_reply"] = True
            lc.stop_reason = "sufficient"
            logger.info(
                "[OpsLoop] op=%s attempt=%d/%d direct_reply chars=%d",
                op_name, attempt, self.max_turns, len(reply.text or ""))
            return False

        lc.attempts.append({
            "attempt": attempt, "status": "op_reply", "errors": [],
        })
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "ok", [])
        logger.info("[OpsLoop] op=%s attempt=%d/%d executor replied",
                    op_name, attempt, self.max_turns)
        if attempt >= self.max_turns:
            fail_lc(lc, "max_attempts")
            return False
        self._append_observation_messages(
            lc, raw_text, op_name, reply.text or "",
            attempt + 1, self.max_turns,
            supports_direct_reply=supports_direct_reply)
        return True

    def _handle_op_error(
        self, lc: LoopContext, attempt: int, outcome: LoopOutcome | None,
        raw_text: str, args: dict, err: OpError, *,
        op_name: str, supports_direct_reply: bool,
    ) -> bool:
        lc.artifacts["last_outcome"] = "error"
        lc.attempts.append({
            "attempt": attempt, "status": "op_error", "errors": [err.code],
        })
        lc.exec_traces.append({
            "step": lc.exec_step,
            "op": op_name,
            "args": dict(args),
            "outcome": "error",
            "code": err.code,
            "retryable": bool(err.retryable),
        })
        trace_store.route(
            "ops", dispatch=op_name, outcome="error",
            code=err.code, retryable=bool(err.retryable))
        lc.llm_seq = emit_llm_calls(
            outcome, lc.llm_seq, "degraded", [err.code])
        logger.warning(
            "[OpsLoop] op=%s attempt=%d/%d executor error code=%s retryable=%s",
            op_name, attempt, self.max_turns, err.code, err.retryable)
        if not err.retryable:
            fail_lc(lc, "tool_error", error=err.code)
            return False
        if attempt >= self.max_turns:
            fail_lc(lc, "max_attempts")
            return False
        lc.artifacts["had_retryable_error"] = True
        self._append_op_error_messages(
            lc, raw_text, op_name, err,
            attempt + 1, self.max_turns,
            supports_direct_reply=supports_direct_reply)
        return True

    def _append_context(self, ctx: TurnContext, role: str, content: str,
                        **meta) -> None:
        payload = dict(ctx.message_meta())
        payload.update(meta)
        append_message(self.message_sink, ctx.session_id, role, content, **payload)

    def _append_tool_result(self, ctx: TurnContext, op_name: str,
                            call_id: str, result: Any) -> None:
        if isinstance(result, OpReply):
            content = str(result.text or "")
        elif isinstance(result, OpError):
            payload = {"error": result.code, "message": result.message,
                       "retryable": bool(result.retryable)}
            safe = _safe_error_details(result.details)
            if safe:
                payload["details"] = safe
            content = json.dumps(payload, ensure_ascii=False, default=str)
        else:
            content = json.dumps({
                "error": "invalid_result",
                "type": type(result).__name__,
            }, ensure_ascii=False)
        self._append_context(ctx, "tool", content,
                             name=op_name, tool_call_id=call_id)

    def _call_executor_with_span(
        self, lc: LoopContext, ctx: TurnContext, op_name: str,
        executor: Any, args: dict,
    ):
        """由 LC 显式开关 ops.exec 父 span，executor 内部可直挂子 step node。"""
        span_id = trace_store.begin_span(
            "ops.exec", kind="action",
            in_={"step": lc.exec_step, "op": op_name, "args": dict(args)},
        )
        t0 = time.perf_counter()
        closed = False
        try:
            view = ReadOnlyTurnView.from_turn(
                ctx, exec_step=lc.exec_step,
                history_source=self.history_source,
                tracer=trace_store.bind_tracer(parent_span_id=span_id),
            )
            result = executor(view, args)
        except Exception as exc:  # noqa: BLE001
            ms = int((time.perf_counter() - t0) * 1000)
            exc_name = type(exc).__name__
            logger.warning(
                "[OpsLoop] op=%s step=%d executor raised: %s",
                op_name, lc.exec_step, exc_name)
            trace_store.end_span(
                span_id, status="error", by="executor_error",
                out={"error": exc_name}, ms=ms,
            )
            closed = True
            return OpError(code="executor_error", message="工具执行异常",
                           retryable=False)
        finally:
            if not closed and "result" not in locals():
                ms = int((time.perf_counter() - t0) * 1000)
                trace_store.end_span(
                    span_id, status="error", by="aborted", ms=ms)
                closed = True

        ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(result, OpReply):
            compact = dict(result.trace) if isinstance(result.trace, dict) else {}
            out = {"need_llm": bool(result.need_llm), **compact}
            span_status = "degraded" if compact.get("rerank_degraded") else "ok"
            trace_store.end_span(span_id, status=span_status, out=out, ms=ms)
            logger.info(
                "[OpsLoop] op=%s step=%d tool result=reply ms=%d "
                "need_llm=%s behavior=%s",
                op_name, lc.exec_step, ms, bool(result.need_llm),
                result.behavior or "-")
            closed = True
            return result
        if isinstance(result, OpError):
            span_status = "degraded" if result.retryable else "error"
            trace_store.end_span(
                span_id, status=span_status, by=result.code,
                out={"retryable": bool(result.retryable)}, ms=ms,
            )
            logger.warning(
                "[OpsLoop] op=%s step=%d tool result=error ms=%d code=%s retryable=%s",
                op_name, lc.exec_step, ms, result.code, bool(result.retryable))
            closed = True
            return result
        logger.warning(
            "[OpsLoop] op=%s step=%d tool result=invalid ms=%d type=%s",
            op_name, lc.exec_step, ms, type(result).__name__)
        trace_store.end_span(
            span_id, status="error", by="invalid_result",
            out={"type": type(result).__name__}, ms=ms,
        )
        closed = True
        return result

    @staticmethod
    def _stage_op_reply(lc: LoopContext, reply: OpReply,
                        op_name: str, args: dict) -> None:
        if reply.behavior:
            lc.artifacts["behavior"] = reply.behavior
        if reply.behavior_detail:
            lc.artifacts["behavior_detail"] = dict(reply.behavior_detail)
        lc.artifacts["last_outcome"] = "reply"
        raw_trace = reply.trace if isinstance(reply.trace, dict) else {}
        lc.exec_traces.append({
            "step": lc.exec_step,
            "op": op_name,
            "args": dict(args),
            "outcome": "reply",
            "need_llm": bool(reply.need_llm),
            **raw_trace,
        })

    @staticmethod
    def _turn_progress(attempt: int, max_turns: int,
                       supports_direct_reply: bool = False) -> str:
        if attempt >= max_turns:
            if supports_direct_reply:
                return ("[轮次进度] 第 %d/%d 轮（最后一轮）：如果已有工具结果或需要追问请直接输出 answer；"
                        "本工具命中后支持直出结果，仍可调用一次 args。"
                        % (attempt, max_turns))
            return ("[轮次进度] 第 %d/%d 轮（最后一轮）：如果已有工具结果，"
                    "请直接输出 answer（参数不足可追问）；不要继续调用工具，"
                    "否则会触发 max_attempts 拒答。"
                    % (attempt, max_turns))
        return ("[轮次进度] 第 %d/%d 轮，还可继续调用工具或输出 answer。"
                % (attempt, max_turns))

    def _append_observation_messages(self, lc: LoopContext, raw_text: str,
                                     op_name: str, observation_text: str,
                                     next_attempt: int,
                                     max_turns: int, *,
                                     supports_direct_reply: bool = False) -> None:
        if raw_text:
            lc.messages.append(assistant_message(raw_text))
        max_obs_chars = int(
            getattr(lc, "max_observation_chars", None)
            or self.max_observation_chars)
        observation = _wrap_untrusted(
            _truncate_observation(observation_text, max_obs_chars))
        lc.messages.append(user_message(
            "工具执行结果（op=%s）：\n%s\n"
            "请基于以上结果输出最终 answer；"
            "如果还需要调用工具，继续只输出 args。\n\n%s"
            % (op_name, observation,
               self._turn_progress(next_attempt, max_turns,
                                   supports_direct_reply))))

    def _append_op_error_messages(self, lc: LoopContext, raw_text: str,
                                  op_name: str, error: OpError,
                                  next_attempt: int, max_turns: int, *,
                                  supports_direct_reply: bool = False) -> None:
        if raw_text:
            lc.messages.append(assistant_message(raw_text))
        max_obs_chars = int(
            getattr(lc, "max_observation_chars", None)
            or self.max_observation_chars)
        detail_text = _format_error_details(error.details)
        detail_block = (
            "\n详情（不可信资料）：\n" + _wrap_untrusted(
                _truncate_observation(detail_text, max_obs_chars))
            if detail_text else "")
        lc.messages.append(user_message(
            "工具校验失败（op=%s, code=%s）：%s%s\n"
            "请根据错误修正 args 后重新调用工具，"
            "或直接输出 answer 向用户追问/说明。\n\n%s"
            % (op_name, error.code, str(error.message)[:600],
               detail_block,
               self._turn_progress(next_attempt, max_turns,
                                   supports_direct_reply))))

    def _mark_aborted(self, lc: LoopContext, attempt: int,
                      outcome: LoopOutcome | None, *,
                      op_name: str | None) -> None:
        lc.attempts.append({
            "attempt": attempt,
            "status": "aborted",
            "errors": [],
        })
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "aborted", [])
        lc.stop_reason = "aborted"
        lc.aborted = True
        lc.error = "aborted"
        logger.warning("[OpsLoop] op=%s aborted at attempt=%d/%d",
                       op_name, attempt, self.max_turns)

    def _mark_provider_error(self, lc: LoopContext,
                             outcome: LoopOutcome | None, code: str) -> None:
        lc.llm_seq = emit_llm_calls(outcome, lc.llm_seq, "error", [code])
        fail_lc(lc, code)

    @staticmethod
    def _compute_refuse_reason(last_status: str) -> str:
        if last_status in ("invalid_json", "invalid_schema", "invalid_state"):
            return last_status
        return "validation_error"

    def _write_aborted_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        trace_store.ops_loop({
            "op": op_name or "",
            "model": loop_result.last_model,
            "max_turns": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "aborted",
            "state": "invalid",
            "errors": [],
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="degraded",
            out={"op": op_name or "", "state": "aborted",
                 "attempts": len(loop_result.attempts)})

    def _write_success_trace(self, ctx: TurnContext, loop_result: LoopResult,
                             max_turns: int, *, op_name: str | None) -> None:
        op = op_name or ""
        artifacts = loop_result.artifacts
        behavior = artifacts.get("behavior")
        if behavior:
            branch = BEHAVIOR_BY_TAG.get(behavior)
            if branch is None:
                raise ValueError("未登记的 executor behavior：%s" % behavior)
            trace_store.set_outcome(
                branch, tag=behavior,
                detail=artifacts.get("behavior_detail"))
        elif artifacts.get("had_retryable_error"):
            trace_store.set_outcome("clarify", tag="ask_clarify", detail={
                "ops": op,
                "code": (last_error_code(loop_result.attempts) or ""),
            })
        else:
            # 未调用工具、模型直接产出 answer：按 OpsLoop 语义归为向用户澄清/追问。
            trace_store.set_outcome("clarify", tag="ask_clarify", detail={
                "ops": op,
                "kind": "direct_answer",
            })

        last_trace: dict = {}
        for item in loop_result.exec_traces:
            if item.get("outcome") == "reply":
                for k, v in item.items():
                    if k not in ("step", "op", "args", "outcome", "need_llm"):
                        last_trace[k] = v

        last_args = artifacts.get("last_args")
        last_outcome = artifacts.get("last_outcome") or "answer"
        direct_reply = bool(artifacts.get("direct_reply"))
        route: dict[str, Any] = {
            "source": "llm",
            "op": op,
            "args": dict(last_args) if isinstance(last_args, dict) else {},
            "outcome": "reply" if last_outcome == "reply" else "answer",
            "direct_reply": direct_reply,
            "next": "generation",
            "validation": {"ok": True, "state": "ops_loop", "errors": []},
            "reason": {"selection": "llm_selected"},
        }
        if last_trace:
            route.update(last_trace)
        if loop_result.exec_traces:
            route["exec_traces"] = list(loop_result.exec_traces)
        if last_outcome == "error" and loop_result.attempts:
            route["last_error"] = (loop_result.attempts[-2]
                                   if len(loop_result.attempts) > 1 else {})

        trace_store.route_ops(route)
        trace_store.route("ops", dispatch=op, outcome=route["outcome"],
                          direct_reply=direct_reply,
                          next="generation")
        trace_store.ops_loop({
            "op": op,
            "model": loop_result.last_model,
            "max_turns": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": "sufficient",
            "state": "answer",
            "errors": [],
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="ok",
            out={"op": op, "state": "answer",
                 "direct_reply": direct_reply,
                 "attempts": len(loop_result.attempts)})
        logger.info("[OpsLoop] op=%s accepted answer attempts=%d",
                    op, len(loop_result.attempts))

    def _write_failure_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        op = op_name or ""
        stop_reason = loop_result.stop_reason or "invalid_state"
        refuse_reason = loop_result.refuse_reason or stop_reason
        validation = loop_result.artifacts.get("validation") or {}
        errors = validation.get("errors") or (
            [loop_result.error] if loop_result.error else [stop_reason])
        clean_errors = [str(e)[:200] for e in errors[:8]]
        route_payload: dict[str, Any] = {
            "source": "llm",
            "op": op,
            "outcome": "refuse",
            "validation": {"ok": False, "state": "ops_loop",
                           "errors": clean_errors},
            "refuse_reason": refuse_reason,
        }
        if loop_result.exec_traces:
            route_payload["exec_traces"] = list(loop_result.exec_traces)
        trace_store.route_ops(route_payload)
        trace_store.route("fallback", kind="refuse", reason=refuse_reason,
                          stop_reason=stop_reason,
                          attempts=len(loop_result.attempts) or 1)
        trace_store.set_outcome("refuse", tag="fallback_refuse", detail={
            "reason": refuse_reason,
            "stop_reason": stop_reason,
        })
        trace_store.ops_loop({
            "op": op,
            "model": loop_result.last_model,
            "max_turns": max_turns,
            "attempts": len(loop_result.attempts),
            "attempt_log": list(loop_result.attempts),
            "stop_reason": stop_reason,
            "state": "invalid",
            "errors": clean_errors,
            "fallback": "refuse",
            "refuse_reason": refuse_reason,
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="degraded",
            out={"op": op, "state": "invalid",
                 "attempts": len(loop_result.attempts),
                 "refuse_reason": refuse_reason,
                 "errors": clean_errors[:3]})
        logger.warning(
            "[OpsLoop] refused: op=%s reason=%s stop=%s errors=%s",
            op, refuse_reason, stop_reason, ", ".join(clean_errors)[:200])
