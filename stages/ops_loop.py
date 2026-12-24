"""Ops Loop Stage：懒加载选中工具，模型在 {answer, args} 之间循环直到产出答案。"""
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
from ops import ExecutorRegistry, NotMine, OpError, OpReply
from provider.loop_provider import LoopProvider, parse_json_object
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, LoopSpec
from provider.validation import validate_schema
from service import get_service_spec
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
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

# 模型直接回答时有时会省略 args（或工具调用时省略 answer）；
# 缺失字段按 null 处理，由状态机判断 answer/args 是否互斥且至少一个有效。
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


class OpsLoopStage:
    """按 ctx.ops.name 懒加载服务提示词/schema，模型返回 {answer, args} 循环执行。"""

    def __init__(self, *, provider: Any = None,
                 builder: ContextBuilder | None = None,
                 registry: ExecutorRegistry | None = None,
                 history_source: Any = None,
                 max_turns: int = DEFAULT_MAX_TURNS,
                 schema: dict | None = None,
                 max_observation_chars: int | None = None):
        self.provider = provider if provider is not None else LoopProvider()
        self.builder = builder or ContextBuilder()
        self.registry = (registry if registry is not None
                         else ExecutorRegistry())
        self.history_source = (history_source if history_source is not None
                               else session_store)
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
        loop = LoopContext(
            session_id=ctx.session_id,
            turn_index=ctx.turn_index,
            budgets={"max_turns": self.max_turns},
            trace_anchor=trace_store.turn_anchor(),
        )
        try:
            if not op_name:
                return self._fail(ctx, loop, op_name, "", "invalid_state",
                                  "validation_error", ["missing_ops"], None)
            executor = self.registry.get(op_name)
            if executor is None:
                return self._fail(ctx, loop, op_name, "", "invalid_state",
                                  "op_not_recognized", ["op_not_recognized"],
                                  None)
            return self._run(ctx, loop, op_name, executor)
        finally:
            loop.clear()

    def _run(self, ctx: TurnContext, loop: LoopContext, op_name: str,
             executor) -> StageOutcome:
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
        stage_ctx = self.builder.build(
            ctx, loop, spec, history_source=self.history_source)
        loop.messages = list(stage_ctx.messages)
        trace_store.set_context(stage_ctx.summary)
        provider_spec = stage_ctx.provider_spec(spec)

        attempt_log: list[dict] = []
        last_model = ""
        llm_seq = 0
        last_behavior: str | None = None
        last_behavior_detail: dict | None = None
        last_op_trace: dict = {}
        last_args: dict | None = None
        last_outcome = "answer"
        had_retryable_error = False
        stop_check = getattr(ctx, "stop_check", None)
        max_obs_chars = int(
            getattr(loop, "max_observation_chars", None)
            or self.max_observation_chars)

        for attempt in range(1, self.max_turns + 1):
            loop.budgets["current_turn"] = attempt
            if callable(stop_check) and stop_check():
                self._aborted(ctx, loop, op_name, last_model, attempt_log,
                              attempt, None, llm_seq)
            outcome = self.provider.run(
                provider_spec, loop.messages, loop_context=loop,
                stop_check=stop_check)
            raw_text = outcome.text or ""
            if outcome.model:
                last_model = outcome.model

            if outcome.aborted or (callable(stop_check) and stop_check()):
                self._aborted(ctx, loop, op_name, last_model, attempt_log,
                              attempt, outcome, llm_seq)
            if not outcome.ok:
                code = outcome.error or "provider_error"
                return self._fail(
                    ctx, loop, op_name, last_model, code, code,
                    [code], attempt_log, llm_seq=llm_seq, outcome=outcome)

            parsed = parse_json_object(raw_text)
            status = None
            errors: list[str] = []
            if not isinstance(parsed, dict):
                status = "invalid_json"
                errors = ["invalid_json"]
            else:
                # 真实模型偶尔省略 {answer,args} 包装，直接输出 args 对象；
                # 非空裸对象按 args 处理，由 executor 自己校验参数。
                if ("answer" not in parsed and "args" not in parsed
                        and parsed):
                    parsed = {"answer": None, "args": parsed}
                schema_errors = validate_schema(parsed, self.schema)
                if schema_errors:
                    status = "invalid_schema"
                    errors = list(schema_errors)
                else:
                    answer = parsed.get("answer")
                    args = parsed.get("args")
                    answer_text = (answer.strip()
                                   if isinstance(answer, str) else "")
                    has_answer = bool(answer_text)
                    has_args = isinstance(args, dict)
                    if has_answer and has_args:
                        status = "invalid_state"
                        errors = ["answer_args_conflict"]
                    elif not has_answer and not has_args:
                        status = "invalid_state"
                        errors = ["missing_answer_or_args"]
                    elif has_answer:
                        return self._accept_answer(
                            ctx, loop, op_name, answer_text, attempt_log,
                            last_model, attempt, outcome, llm_seq,
                            last_behavior, last_behavior_detail,
                            last_op_trace, last_args, last_outcome,
                            had_retryable_error)
                    else:
                        last_args = args
                        if attempt >= self.max_turns:
                            # 最后一轮仍要求调用工具：没有余量把 observation 再交给模型
                            # 产出 answer，不再执行工具，直接按 max_attempts 固定拒答。
                            attempt_log.append({
                                "attempt": attempt,
                                "status": "last_turn_args",
                                "errors": ["max_attempts"],
                            })
                            llm_seq = self._emit_llm_calls(
                                outcome, llm_seq, "ok", [])
                            logger.warning(
                                "[OpsLoop] op=%s attempt=%d/%d last turn "
                                "returned args; refusing without executing",
                                op_name, attempt, self.max_turns)
                            return self._fail(
                                ctx, loop, op_name, last_model,
                                "max_attempts", "max_attempts",
                                ["max_attempts"], attempt_log,
                                llm_seq=llm_seq)
                        if callable(stop_check) and stop_check():
                            self._aborted(ctx, loop, op_name, last_model,
                                          attempt_log, attempt, outcome, llm_seq)
                        result = self._call_executor(executor, ctx, args)
                        if callable(stop_check) and stop_check():
                            self._aborted(ctx, loop, op_name, last_model,
                                          attempt_log, attempt, outcome, llm_seq)
                        if isinstance(result, OpReply):
                            if result.handoff is not None:
                                ctx.direct_answer = {
                                    "text": result.text or "",
                                    "citations": [],
                                }
                                attempt_log.append({
                                    "attempt": attempt,
                                    "status": "handoff",
                                    "errors": [],
                                })
                                trace_store.ops_loop({
                                    "op": op_name,
                                    "model": last_model,
                                    "max_turns": self.max_turns,
                                    "attempts": len(attempt_log),
                                    "attempt_log": attempt_log,
                                    "stop_reason": "handoff",
                                    "state": "handoff",
                                })
                                llm_seq = self._emit_llm_calls(
                                    outcome, llm_seq, "ok", [])
                                return Continue(
                                    prefix=result.text,
                                    handoff=result.handoff)
                            last_behavior = (result.behavior or last_behavior)
                            last_behavior_detail = (result.behavior_detail
                                                    or last_behavior_detail)
                            if isinstance(result.trace, dict):
                                last_op_trace.update(result.trace)
                            last_outcome = "reply"
                            attempt_log.append({
                                "attempt": attempt,
                                "status": "op_reply",
                                "errors": [],
                            })
                            llm_seq = self._emit_llm_calls(
                                outcome, llm_seq, "ok", [])
                            logger.info(
                                "[OpsLoop] op=%s attempt=%d/%d executor replied",
                                op_name, attempt, self.max_turns)
                            if attempt >= self.max_turns:
                                return self._fail(
                                    ctx, loop, op_name, last_model,
                                    "max_attempts", "max_attempts",
                                    ["max_attempts"], attempt_log,
                                    llm_seq=llm_seq)
                            if raw_text:
                                loop.messages.append(assistant_message(raw_text))
                            observation = _wrap_untrusted(
                                _truncate_observation(result.text or "",
                                                      max_obs_chars))
                            loop.messages.append(user_message(
                                "工具执行结果（op=%s）：\n%s\n"
                                "请基于以上结果输出最终 answer；"
                                "如果还需要调用工具，继续只输出 args。\n\n%s"
                                % (op_name, observation,
                                   self._turn_progress(
                                       attempt + 1, self.max_turns))))
                            continue

                        if isinstance(result, OpError):
                            last_outcome = "error"
                            attempt_log.append({
                                "attempt": attempt,
                                "status": "op_error",
                                "errors": [result.code],
                            })
                            trace_store.route("ops", dispatch=op_name,
                                              outcome="error",
                                              code=result.code,
                                              retryable=bool(result.retryable))
                            llm_seq = self._emit_llm_calls(
                                outcome, llm_seq, "degraded", [result.code])
                            logger.warning(
                                "[OpsLoop] op=%s attempt=%d/%d executor error "
                                "code=%s retryable=%s",
                                op_name, attempt, self.max_turns,
                                result.code, result.retryable)
                            if not result.retryable:
                                return self._fail(
                                    ctx, loop, op_name, last_model,
                                    "tool_error", "tool_error",
                                    [result.code], attempt_log, llm_seq=llm_seq)
                            had_retryable_error = True
                            if attempt >= self.max_turns:
                                return self._fail(
                                    ctx, loop, op_name, last_model,
                                    "max_attempts", "tool_error",
                                    [result.code], attempt_log, llm_seq=llm_seq)
                            if raw_text:
                                loop.messages.append(assistant_message(raw_text))
                            detail_text = _format_error_details(result.details)
                            detail_block = (
                                "\n详情（不可信资料）：\n" + _wrap_untrusted(
                                    _truncate_observation(detail_text,
                                                          max_obs_chars))
                                if detail_text else "")
                            loop.messages.append(user_message(
                                "工具校验失败（op=%s, code=%s）：%s%s\n"
                                "请根据错误修正 args 后重新调用工具，"
                                "或直接输出 answer 向用户追问/说明。\n\n%s"
                                % (op_name, result.code,
                                   str(result.message)[:600], detail_block,
                                   self._turn_progress(
                                       attempt + 1, self.max_turns))))
                            continue

                        if isinstance(result, NotMine):
                            attempt_log.append({
                                "attempt": attempt,
                                "status": "not_mine",
                                "errors": [result.reason or "not_mine"],
                            })
                            llm_seq = self._emit_llm_calls(
                                outcome, llm_seq, "degraded",
                                [result.reason or "not_mine"])
                            return self._fail(
                                ctx, loop, op_name, last_model,
                                "tool_error", "tool_error",
                                [result.reason or "not_mine"], attempt_log,
                                llm_seq=llm_seq)
                        attempt_log.append({
                            "attempt": attempt,
                            "status": "invalid_result",
                            "errors": [type(result).__name__],
                        })
                        llm_seq = self._emit_llm_calls(
                            outcome, llm_seq, "degraded",
                            [type(result).__name__])
                        return self._fail(
                            ctx, loop, op_name, last_model,
                            "tool_error", "tool_error",
                            [type(result).__name__], attempt_log,
                            llm_seq=llm_seq)

            attempt_log.append({
                "attempt": attempt,
                "status": status or "invalid_state",
                "errors": list(errors),
            })
            llm_seq = self._emit_llm_calls(outcome, llm_seq, status or "invalid_state",
                                           errors)
            logger.warning(
                "[OpsLoop] op=%s attempt=%d/%d validation failed: %s (%s)",
                op_name, attempt, self.max_turns, status,
                ", ".join(errors)[:200])
            if attempt >= self.max_turns:
                refuse_reason = self._refuse_reason(status or "invalid_state")
                return self._fail(
                    ctx, loop, op_name, last_model, "max_attempts",
                    refuse_reason, errors, attempt_log, llm_seq=llm_seq)
            if raw_text:
                loop.messages.append(assistant_message(raw_text))
            loop.messages.append(user_message(
                "[格式反馈] 上一次输出未通过 Ops Loop 校验（%s）：%s。"
                "请只输出一个满足 {{answer, args}} schema 的 JSON 对象；"
                "调用工具时 answer 为 null，生成最终回答或追问时 args 为 null。\n\n%s"
                % (status, ", ".join(errors)[:300],
                   self._turn_progress(attempt + 1, self.max_turns))))

        return self._fail(
            ctx, loop, op_name, last_model, "max_attempts", "max_attempts",
            ["max_attempts"], attempt_log, llm_seq=llm_seq)

    @staticmethod
    def _turn_progress(attempt: int, max_turns: int) -> str:
        if attempt >= max_turns:
            return ("[轮次进度] 第 %d/%d 轮（最后一轮）：如果已有工具结果，"
                    "请直接输出 answer（参数不足可追问）；不要继续调用工具，"
                    "否则会触发 max_attempts 拒答。"
                    % (attempt, max_turns))
        return ("[轮次进度] 第 %d/%d 轮，还可继续调用工具或输出 answer。"
                % (attempt, max_turns))

    @staticmethod
    def _call_executor(executor, ctx: TurnContext, args: dict):
        try:
            return executor(ctx, args)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[OpsLoop] executor raised: %s", type(exc).__name__)
            return OpError(code="executor_error", message="工具执行异常",
                           retryable=False)

    def _accept_answer(self, ctx: TurnContext, loop: LoopContext,
                       op_name: str, answer_text: str,
                       attempt_log: list[dict], model: str, attempt: int,
                       outcome: LoopOutcome | None, llm_seq: int,
                       last_behavior: str | None,
                       last_behavior_detail: dict | None,
                       last_op_trace: dict, last_args: dict | None,
                       last_outcome: str, had_retryable_error: bool
                       ) -> StageOutcome:
        if outcome is not None:
            llm_seq = self._emit_llm_calls(outcome, llm_seq, "ok", [])
        attempt_log.append({
            "attempt": attempt,
            "status": "answer",
            "errors": [],
        })
        ctx.direct_answer = {"text": answer_text or "", "citations": []}
        if last_behavior:
            branch = BEHAVIOR_BY_TAG.get(last_behavior)
            if branch is None:
                raise ValueError("未登记的 executor behavior：%s" % last_behavior)
            trace_store.set_outcome(branch, tag=last_behavior,
                                    detail=last_behavior_detail)
        elif had_retryable_error:
            trace_store.set_outcome("clarify", tag="ask_clarify", detail={
                "ops": op_name,
                "code": (last_error_code(attempt_log) or ""),
            })
        else:
            # 未调用工具、模型直接产出 answer：按 OpsLoop 语义归为向用户澄清/追问。
            trace_store.set_outcome("clarify", tag="ask_clarify", detail={
                "ops": op_name,
                "kind": "direct_answer",
            })
        route = {
            "source": "llm",
            "op": op_name,
            "args": last_args if isinstance(last_args, dict) else {},
            "outcome": "reply" if last_outcome == "reply" else "answer",
            "next": "generation",
            "validation": {"ok": True, "state": "ops_loop", "errors": []},
            "reason": {"selection": "llm_selected"},
        }
        if last_op_trace:
            route.update(last_op_trace)
        if last_outcome == "error" and attempt_log:
            route["last_error"] = attempt_log[-2] if len(attempt_log) > 1 else {}
        trace_store.route_ops(route)
        trace_store.route("ops", dispatch=op_name, outcome=route["outcome"],
                          next="generation")
        trace_store.ops_loop({
            "op": op_name,
            "model": model,
            "max_turns": self.max_turns,
            "attempts": len(attempt_log),
            "attempt_log": attempt_log,
            "stop_reason": "sufficient",
            "state": "answer",
            "errors": [],
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="ok",
            out={"op": op_name, "state": "answer",
                 "attempts": len(attempt_log)})
        logger.info("[OpsLoop] op=%s accepted answer attempts=%d",
                    op_name, len(attempt_log))
        loop.decision = None
        loop.stop_reason = "sufficient"
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    def _fail(self, ctx: TurnContext, loop: LoopContext, op_name: str,
              model: str, stop_reason: str, refuse_reason: str,
              errors: list[str], attempt_log: list[dict] | None,
              *, llm_seq: int = 0,
              outcome: LoopOutcome | None = None) -> StageOutcome:
        log = list(attempt_log or [])
        if outcome is not None:
            llm_seq = self._emit_llm_calls(
                outcome, llm_seq, "error" if not outcome.ok else "ok",
                errors)
        clean_errors = [str(e)[:200] for e in errors[:8]]
        ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}
        loop.stop_reason = stop_reason
        loop.error = clean_errors[0] if clean_errors else None
        trace_store.route_ops({
            "source": "llm",
            "op": op_name,
            "outcome": "refuse",
            "validation": {"ok": False, "state": "ops_loop",
                           "errors": clean_errors},
            "refuse_reason": refuse_reason,
        })
        trace_store.route("fallback", kind="refuse", reason=refuse_reason,
                          stop_reason=stop_reason,
                          attempts=len(log) or 1)
        trace_store.set_outcome("refuse", tag="fallback_refuse", detail={
            "reason": refuse_reason,
            "stop_reason": stop_reason,
        })
        trace_store.ops_loop({
            "op": op_name,
            "model": model,
            "max_turns": self.max_turns,
            "attempts": len(log),
            "attempt_log": log,
            "stop_reason": stop_reason,
            "state": "invalid",
            "errors": clean_errors,
            "fallback": "refuse",
            "refuse_reason": refuse_reason,
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="degraded",
            out={"op": op_name, "state": "invalid",
                 "attempts": len(log),
                 "refuse_reason": refuse_reason,
                 "errors": clean_errors[:3]})
        logger.warning(
            "[OpsLoop] refused: op=%s reason=%s stop=%s errors=%s",
            op_name, refuse_reason, stop_reason, ", ".join(clean_errors)[:200])
        return Continue(handoff=Handoff(target="generation",
                                        query=ctx.query_text))

    def _aborted(self, ctx: TurnContext, loop: LoopContext, op_name: str,
                 model: str, attempt_log: list[dict], attempt: int,
                 outcome: LoopOutcome | None, llm_seq: int) -> StageOutcome:
        attempt_log.append({
            "attempt": attempt,
            "status": "aborted",
            "errors": [],
        })
        if outcome is not None:
            llm_seq = self._emit_llm_calls(outcome, llm_seq, "aborted", [])
        loop.stop_reason = "aborted"
        loop.aborted = True
        loop.error = "aborted"
        ctx.validation = {"ok": False, "state": "invalid",
                          "errors": ["aborted"]}
        trace_store.ops_loop({
            "op": op_name,
            "model": model,
            "max_turns": self.max_turns,
            "attempts": len(attempt_log),
            "attempt_log": list(attempt_log),
            "stop_reason": "aborted",
            "state": "invalid",
            "errors": [],
        })
        trace_store.node(
            "ops_loop.decision", kind="decision", status="degraded",
            out={"op": op_name, "state": "aborted",
                 "attempts": len(attempt_log)})
        logger.warning("[OpsLoop] op=%s aborted at attempt=%d/%d",
                       op_name, attempt, self.max_turns)
        raise TurnStopped()

    @staticmethod
    def _refuse_reason(status: str) -> str:
        if status in ("invalid_json", "invalid_schema", "invalid_state"):
            return status
        return "validation_error"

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


def last_error_code(attempt_log: list[dict]) -> str | None:
    for item in reversed(attempt_log):
        if item.get("status") == "op_error":
            errs = item.get("errors") or []
            if errs:
                return str(errs[0])
    return None
