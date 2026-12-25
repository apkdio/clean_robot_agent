"""Ops Loop Stage：基于 SC -> LC -> SC 骨架的工具参数/observation 循环。"""
from __future__ import annotations

import json
from typing import Any

from common.config import get_loop_config
from common.logging import get_logger
from common.prompts import load_prompt, render_text
from common.word_dict import REFUSE_REPLY
from context import store as session_store
from context.builder import ContextBuilder
from context.turn_context import TurnContext
from ops import ExecutorRegistry, OpError
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, LoopResult, LoopSpec
from provider.validation import validate_schema
from service import get_service_spec
from stages.contracts import Continue, Handoff, StageOutcome
from stages.loop_base import LoopStageBase, ParsedLoopStep
from trace import sidecar
from trace import store as trace_store
from trace.schema import BEHAVIOR_BY_TAG

logger = get_logger("stages.ops_loop")

DEFAULT_MAX_TURNS = 3
DEFAULT_MAX_OBSERVATION_CHARS = 4000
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
最多 $max_turns 轮模型输出；最后一轮不要继续调用工具，应直接输出 answer。"""


def build_ops_loop_system_prompt(op_name: str, tool_skill: str,
                                 max_turns: int) -> str:
    template = load_prompt("ops_loop", DEFAULT_OPS_SYSTEM_PROMPT)
    return render_text("ops_loop", template, {
        "op_name": op_name,
        "tool_skill": (tool_skill or "").strip(),
        "max_turns": int(max_turns),
    })


def last_error_code(attempt_log: list[dict]) -> str | None:
    for item in reversed(attempt_log):
        if item.get("status") == "op_error":
            errs = item.get("errors") or []
            if errs:
                return str(errs[0])
    return None


class OpsLoopStage(LoopStageBase):
    """按 ctx.ops.name 懒加载服务提示词/schema，通过 SC -> LC -> SC 循环执行工具。"""

    stage_name = "ops_loop"

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 registry: ExecutorRegistry | None = None,
                 history_source: Any = None,
                 max_turns: int | None = None,
                 schema: dict | None = None,
                 max_observation_chars: int | None = None):
        active_provider = provider if provider is not None else LoopProvider()
        active_history = (history_source if history_source is not None
                          else session_store)
        super().__init__(
            provider=active_provider,
            builder=builder,
            history_source=active_history,
            logger=logger,
        )
        self.registry = (registry if registry is not None
                         else ExecutorRegistry())
        if max_turns is None:
            max_turns = get_loop_config().get(
                "ops_max_turns", DEFAULT_MAX_TURNS)
        self.max_turns = max(1, int(max_turns))
        if max_observation_chars is None:
            provider_config = getattr(self.provider, "config", None)
            max_observation_chars = getattr(
                provider_config, "max_observation_chars", None)
            if max_observation_chars is None:
                max_observation_chars = get_loop_config().get(
                    "max_observation_chars", DEFAULT_MAX_OBSERVATION_CHARS)
        self.max_observation_chars = max(1, int(max_observation_chars))
        self.schema = schema if schema is not None else OPS_LOOP_OUTPUT_SCHEMA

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
        tool = service.get("tool")
        tool_skill = tool.render() if tool is not None else service.get("prompt") or ""
        system_prompt = build_ops_loop_system_prompt(
            op_name, tool_skill, self.max_turns)
        spec = LoopSpec(
            stage="ops_loop",
            system=system_prompt,
            schema=self.schema,
            max_turns=self.max_turns,
            tools=[],
            invalid_retries=0,
            max_observation_chars=self.max_observation_chars,
        )
        return self._run_loop_stage(
            ctx, spec,
            max_turns=self.max_turns,
            budgets={"max_turns": self.max_turns},
            max_observation_chars=self.max_observation_chars,
            op_name=op_name,
            executor=executor,
            supports_direct_reply=bool(service.get("supports_direct_reply")),
            allow_last_turn_exec=True,
        )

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
            validation={"ok": False, "state": "ops_loop", "errors": list(errors)},
        )
        self._settle_failure_to_tc(ctx, result)
        self._write_failure_trace(result, self.max_turns, op_name=op_name)
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    def _parse_and_validate_step(self, raw_text: str) -> ParsedLoopStep:
        parsed = parse_json_object(raw_text, self.schema)
        if not isinstance(parsed, dict):
            return ParsedLoopStep(
                ok=False, status="invalid_json", errors=["invalid_json"])
        # 真实模型偶尔省略 {answer,args} 包装，直接输出 args 对象；
        # 非空裸对象按 args 处理，由 executor 自己校验参数。
        if "answer" not in parsed and "args" not in parsed and parsed:
            parsed = {"answer": None, "args": parsed}
        schema_errors = validate_schema(parsed, self.schema)
        if schema_errors:
            return ParsedLoopStep(
                ok=False, status="invalid_schema", errors=list(schema_errors))

        answer = parsed.get("answer")
        args = parsed.get("args")
        answer_text = answer.strip() if isinstance(answer, str) else ""
        has_answer = bool(answer_text)
        has_args = isinstance(args, dict)
        if has_answer and has_args:
            return ParsedLoopStep(
                ok=False, status="invalid_state",
                errors=["answer_args_conflict"])
        if not has_answer and not has_args:
            return ParsedLoopStep(
                ok=False, status="invalid_state",
                errors=["missing_answer_or_args"])
        if has_answer:
            return ParsedLoopStep(
                ok=True, is_terminal=True, answer_text=answer_text)
        return ParsedLoopStep(ok=True, is_terminal=False, args=args)

    def _accept_terminal_in_lc(self, lc: LoopContext, attempt: int,
                               outcome: LoopOutcome,
                               parsed: ParsedLoopStep) -> None:
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "ok", [])
        lc.attempts.append({
            "attempt": attempt,
            "status": "answer",
            "errors": [],
        })
        lc.direct_answer = {"text": parsed.answer_text or "", "citations": []}
        lc.stop_reason = "sufficient"

    def _record_invalid_attempt(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome,
                                parsed: ParsedLoopStep, *,
                                op_name: str | None) -> None:
        status = parsed.status or "invalid_state"
        errors = list(parsed.errors or [status])
        lc.attempts.append({
            "attempt": attempt,
            "status": status,
            "errors": errors,
        })
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, status, errors)
        sidecar.event(
            "attempt", stage="ops_loop", op=op_name, attempt=attempt,
            status=status, errors=errors[:4],
        )
        self.logger.warning(
            "[OpsLoop] op=%s attempt=%d/%d validation failed: %s (%s)",
            op_name, attempt, self.max_turns, status,
            ", ".join(errors)[:200])

    def _invalid_feedback(self, status: str, errors: list[str], attempt: int,
                          details: list[str], max_turns: int, *,
                          supports_direct_reply: bool = False) -> str:
        return (
            "[格式反馈] 上一次输出未通过 Ops Loop 校验（%s）：%s。"
            "请只输出一个满足 {{answer, args}} schema 的 JSON 对象；"
            "调用工具时 answer 为 null，生成最终回答或追问时 args 为 null。\n\n%s"
        ) % (status, ", ".join(errors)[:300],
             self._turn_progress(attempt + 1, max_turns, supports_direct_reply))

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

    def _mark_lc_aborted(self, lc: LoopContext, attempt: int,
                         outcome: LoopOutcome | None, *,
                         op_name: str | None) -> None:
        lc.attempts.append({
            "attempt": attempt,
            "status": "aborted",
            "errors": [],
        })
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "aborted", [])
        lc.stop_reason = "aborted"
        lc.aborted = True
        lc.error = "aborted"
        self.logger.warning("[OpsLoop] op=%s aborted at attempt=%d/%d",
                            op_name, attempt, self.max_turns)

    def _mark_lc_provider_error(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome, code: str, *,
                                op_name: str | None) -> None:
        lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "error", [code])
        lc.stop_reason = code
        lc.error = code
        lc.refuse_reason = code

    def _compute_refuse_reason(self, stop_reason: str, last_status: str,
                               errors: list[str]) -> str:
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
        if loop_result.behavior:
            branch = BEHAVIOR_BY_TAG.get(loop_result.behavior)
            if branch is None:
                raise ValueError("未登记的 executor behavior：%s"
                                 % loop_result.behavior)
            trace_store.set_outcome(
                branch, tag=loop_result.behavior,
                detail=loop_result.behavior_detail)
        elif loop_result.had_retryable_error:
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

        route: dict[str, Any] = {
            "source": "llm",
            "op": op,
            "args": (dict(loop_result.last_args)
                     if isinstance(loop_result.last_args, dict) else {}),
            "outcome": "reply" if loop_result.last_outcome == "reply" else "answer",
            "direct_reply": bool(loop_result.direct_reply),
            "next": "generation",
            "validation": {"ok": True, "state": "ops_loop", "errors": []},
            "reason": {"selection": "llm_selected"},
        }
        if last_trace:
            route.update(last_trace)
        if loop_result.exec_traces:
            route["exec_traces"] = list(loop_result.exec_traces)
        if loop_result.last_outcome == "error" and loop_result.attempts:
            route["last_error"] = (loop_result.attempts[-2]
                                   if len(loop_result.attempts) > 1 else {})

        trace_store.route_ops(route)
        trace_store.route("ops", dispatch=op, outcome=route["outcome"],
                          direct_reply=bool(loop_result.direct_reply),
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
                 "direct_reply": bool(loop_result.direct_reply),
                 "attempts": len(loop_result.attempts)})
        self.logger.info("[OpsLoop] op=%s accepted answer attempts=%d",
                         op, len(loop_result.attempts))

    def _write_failure_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        op = op_name or ""
        stop_reason = loop_result.stop_reason or "invalid_state"
        refuse_reason = loop_result.refuse_reason or stop_reason
        errors = (loop_result.validation or {}).get("errors") or (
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
        self.logger.warning(
            "[OpsLoop] refused: op=%s reason=%s stop=%s errors=%s",
            op, refuse_reason, stop_reason, ", ".join(clean_errors)[:200])

    @staticmethod
    def _to_success_outcome(ctx: TurnContext,
                            loop_result: LoopResult) -> StageOutcome:
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))
