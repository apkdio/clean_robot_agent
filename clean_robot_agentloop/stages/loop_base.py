"""AgentLoop / OpsLoop 共用的 SC -> LC -> SC 三段式执行骨架与只读 Turn 视图。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from common.word_dict import REFUSE_REPLY
from context.builder import ContextBuilder, summarize_context
from context.lifecycle import stage_context
from context.turn_context import TurnContext
from ops import OpError, OpReply
from provider.messages import assistant_message, user_message
from provider.types import LoopContext, LoopOutcome, LoopResult, LoopSpec
from stages.contracts import Continue, Handoff, StageOutcome, TurnStopped
from trace import sidecar
from trace import store as trace_store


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

    @property
    def query_text(self) -> str:
        return self.effective_query or self.raw_query

    @classmethod
    def from_turn(cls, ctx: TurnContext, *,
                  exec_step: int = 0) -> "ReadOnlyTurnView":
        understanding = (dict(ctx.understanding)
                         if isinstance(ctx.understanding, dict) else {})
        ops = dict(ctx.ops) if isinstance(ctx.ops, dict) else None
        step = max(0, int(exec_step))
        return cls(
            session_id=str(getattr(ctx, "session_id", "") or ""),
            turn_index=getattr(ctx, "turn_index", None),
            raw_query=str(getattr(ctx, "raw_query", "") or ""),
            effective_query=str(getattr(ctx, "effective_query", "") or ""),
            understanding=understanding,
            ops=ops,
            exec_step=step,
            stage_facts={"knowledge_search_step": max(0, step - 1)},
        )


@dataclass
class ParsedLoopStep:
    ok: bool
    status: str = ""
    errors: list[str] = field(default_factory=list)
    is_terminal: bool = False
    decision: dict | None = None
    validation: Any = None
    decision_state: str | None = None
    answer_text: str = ""
    args: dict | None = None
    details: list[str] = field(default_factory=list)


def _merge_evidence(existing: list[dict], evidence: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}
    order: list[str] = []
    for item in list(existing or []) + list(evidence or []):
        if not isinstance(item, dict):
            continue
        cid = str(item.get("cid") or "")
        key = cid or "text:%s" % hash(str(item.get("text") or ""))
        if key not in merged:
            order.append(key)
        merged[key] = dict(item)
    return [merged[key] for key in order]


def _compact_exec_trace(trace_data: dict | None) -> dict:
    """剥离仅用于 TC 结算的大体积暂存字段（如 evidence 文本列表），保 route.ops 紧凑。"""
    if not isinstance(trace_data, dict):
        return {}
    return {
        k: v for k, v in trace_data.items()
        if k not in ("evidence", "retrieval_result")
    }


class LoopStageBase:
    """统一管理 SC 备场 -> LC 循环（含 ops.exec span）-> SC 结算的公共骨架。"""

    stage_name: str = ""

    def __init__(self, *, provider: Any, builder: ContextBuilder | None,
                 history_source: Any, logger: Any):
        self.provider = provider
        self.builder = builder or ContextBuilder()
        self.history_source = history_source
        self.logger = logger

    def _run_loop_stage(
        self,
        ctx: TurnContext,
        spec: LoopSpec,
        *,
        max_turns: int,
        budgets: dict,
        max_observation_chars: int | None = None,
        op_name: str | None = None,
        executor: Any = None,
        supports_direct_reply: bool = False,
        allow_last_turn_exec: bool = False,
    ) -> StageOutcome:
        stop_check = getattr(ctx, "stop_check", None)
        with stage_context(ctx, stage=self.stage_name, budgets=budgets) as sc:
            sc.prepare_prompt(
                self.builder, ctx, spec, history_source=self.history_source)
            provider_spec = sc.provider_spec(spec)

            with sc.open_loop(
                budgets=budgets,
                max_observation_chars=max_observation_chars,
            ) as lc:
                self._run_lc_turns(
                    ctx, sc, lc, provider_spec,
                    max_turns=max_turns,
                    stop_check=stop_check,
                    op_name=op_name,
                    executor=executor,
                    supports_direct_reply=supports_direct_reply,
                    allow_last_turn_exec=allow_last_turn_exec,
                )

            loop_result = sc.loop_result
            if loop_result is None:
                raise RuntimeError("LoopStage 未生成 LoopResult")

            if loop_result.aborted:
                self._write_aborted_trace(loop_result, max_turns, op_name=op_name)
                raise TurnStopped()

            if loop_result.ok:
                self._settle_to_tc(ctx, loop_result)
                self._write_success_trace(
                    ctx, loop_result, max_turns, op_name=op_name)
                return self._to_success_outcome(ctx, loop_result)

            self._settle_failure_to_tc(ctx, loop_result)
            self._write_failure_trace(
                loop_result, max_turns, op_name=op_name)
            return Continue(handoff=Handoff(
                target="generation", query=ctx.query_text))

    def _run_lc_turns(
        self,
        ctx: TurnContext,
        sc: Any,
        lc: LoopContext,
        provider_spec: LoopSpec,
        *,
        max_turns: int,
        stop_check: Callable[[], bool] | None,
        op_name: str | None,
        executor: Any,
        supports_direct_reply: bool,
        allow_last_turn_exec: bool,
    ) -> None:
        last_invalid_status = "invalid_state"
        last_errors: list[str] = []

        for attempt in range(1, max_turns + 1):
            lc.budgets["current_turn"] = attempt
            if callable(stop_check) and stop_check():
                self._mark_lc_aborted(
                    lc, attempt, None, op_name=op_name)
                return

            trace_store.record_context(summarize_context(
                provider_spec.system, lc.messages,
                stage=self.stage_name, attempt=attempt,
                base_summary=sc.summary, op=op_name,
            ))
            outcome = self.provider.run(
                provider_spec, lc.messages, loop_context=lc,
                stop_check=stop_check)
            raw_text = outcome.text or ""
            if outcome.model:
                lc.last_model = outcome.model

            if outcome.aborted or (callable(stop_check) and stop_check()):
                self._mark_lc_aborted(
                    lc, attempt, outcome, op_name=op_name)
                return

            if not outcome.ok:
                code = outcome.error or "provider_error"
                self._mark_lc_provider_error(
                    lc, attempt, outcome, code, op_name=op_name)
                return

            parsed = self._parse_and_validate_step(raw_text)
            if not parsed.ok:
                last_invalid_status = parsed.status or "invalid_state"
                last_errors = list(parsed.errors or [last_invalid_status])
                self._record_invalid_attempt(
                    lc, attempt, outcome, parsed, op_name=op_name)
                if attempt >= max_turns:
                    lc.stop_reason = "max_attempts"
                    lc.error = last_errors[0] if last_errors else "max_attempts"
                    lc.refuse_reason = self._compute_refuse_reason(
                        "max_attempts", last_invalid_status, last_errors)
                    lc.validation = {
                        "ok": False, "state": "invalid",
                        "errors": list(last_errors),
                    }
                    return
                if raw_text:
                    lc.messages.append(assistant_message(raw_text))
                lc.messages.append(user_message(self._invalid_feedback(
                    last_invalid_status, last_errors, attempt,
                    parsed.details, max_turns,
                    supports_direct_reply=supports_direct_reply)))
                continue

            if parsed.is_terminal:
                self._accept_terminal_in_lc(lc, attempt, outcome, parsed)
                return

            if executor is None or parsed.args is None:
                last_invalid_status = "invalid_state"
                last_errors = ["invalid_state"]
                lc.stop_reason = "invalid_state"
                lc.error = "invalid_state"
                lc.refuse_reason = "invalid_state"
                return

            lc.last_args = parsed.args
            if attempt >= max_turns and not (
                    allow_last_turn_exec and supports_direct_reply):
                trace_store.node(
                    "ops.exec", kind="action", status="skipped",
                    by="last_turn_args",
                    in_={"step": lc.exec_step + 1, "op": op_name or "-"},
                )
                lc.attempts.append({
                    "attempt": attempt,
                    "status": "last_turn_args",
                    "errors": ["max_attempts"],
                })
                lc.llm_seq = self._emit_llm_calls(outcome, lc.llm_seq, "ok", [])
                self.logger.warning(
                    "[OpsLoop] op=%s attempt=%d/%d last turn returned args; "
                    "refusing without executing",
                    op_name, attempt, max_turns)
                lc.stop_reason = "max_attempts"
                lc.error = "max_attempts"
                lc.refuse_reason = "max_attempts"
                return

            if callable(stop_check) and stop_check():
                trace_store.node(
                    "ops.exec", kind="action", status="skipped",
                    by="aborted",
                    in_={"step": lc.exec_step + 1, "op": op_name or "-"},
                )
                self._mark_lc_aborted(lc, attempt, outcome, op_name=op_name)
                return

            lc.exec_step += 1
            exec_res = self._call_executor_with_span(
                lc, ctx, op_name or "", executor, parsed.args)

            if callable(stop_check) and stop_check():
                self._mark_lc_aborted(lc, attempt, outcome, op_name=op_name)
                return

            if isinstance(exec_res, OpReply):
                self._stage_op_reply(lc, exec_res, op_name or "", parsed.args)
                if not exec_res.need_llm:
                    lc.attempts.append({
                        "attempt": attempt,
                        "status": "direct_reply",
                        "errors": [],
                    })
                    lc.llm_seq = self._emit_llm_calls(
                        outcome, lc.llm_seq, "ok", [])
                    lc.direct_answer = {
                        "text": exec_res.text or "", "citations": [],
                    }
                    lc.direct_reply = True
                    lc.stop_reason = "sufficient"
                    return
                lc.attempts.append({
                    "attempt": attempt,
                    "status": "op_reply",
                    "errors": [],
                })
                lc.llm_seq = self._emit_llm_calls(
                    outcome, lc.llm_seq, "ok", [])
                self.logger.info(
                    "[OpsLoop] op=%s attempt=%d/%d executor replied",
                    op_name, attempt, max_turns)
                if attempt >= max_turns:
                    lc.stop_reason = "max_attempts"
                    lc.error = "max_attempts"
                    lc.refuse_reason = "max_attempts"
                    return
                self._append_observation_messages(
                    lc, raw_text, op_name or "", exec_res.text or "",
                    attempt + 1, max_turns,
                    supports_direct_reply=supports_direct_reply)
                continue

            if isinstance(exec_res, OpError):
                lc.last_outcome = "error"
                lc.attempts.append({
                    "attempt": attempt,
                    "status": "op_error",
                    "errors": [exec_res.code],
                })
                lc.exec_traces.append({
                    "step": lc.exec_step,
                    "op": op_name or "",
                    "args": dict(parsed.args),
                    "outcome": "error",
                    "code": exec_res.code,
                    "retryable": bool(exec_res.retryable),
                })
                trace_store.route(
                    "ops", dispatch=op_name, outcome="error",
                    code=exec_res.code, retryable=bool(exec_res.retryable))
                lc.llm_seq = self._emit_llm_calls(
                    outcome, lc.llm_seq, "degraded", [exec_res.code])
                self.logger.warning(
                    "[OpsLoop] op=%s attempt=%d/%d executor error "
                    "code=%s retryable=%s",
                    op_name, attempt, max_turns,
                    exec_res.code, exec_res.retryable)
                if not exec_res.retryable:
                    lc.stop_reason = "tool_error"
                    lc.error = exec_res.code
                    lc.refuse_reason = "tool_error"
                    return
                if attempt >= max_turns:
                    lc.stop_reason = "max_attempts"
                    lc.error = "max_attempts"
                    lc.refuse_reason = "max_attempts"
                    return
                lc.had_retryable_error = True
                self._append_op_error_messages(
                    lc, raw_text, op_name or "", exec_res,
                    attempt + 1, max_turns,
                    supports_direct_reply=supports_direct_reply)
                continue

            bad_type = type(exec_res).__name__
            lc.attempts.append({
                "attempt": attempt,
                "status": "invalid_result",
                "errors": [bad_type],
            })
            lc.llm_seq = self._emit_llm_calls(
                outcome, lc.llm_seq, "degraded", [bad_type])
            lc.stop_reason = "tool_error"
            lc.error = bad_type
            lc.refuse_reason = "tool_error"
            return

        lc.stop_reason = "max_attempts"
        lc.error = last_errors[0] if last_errors else "max_attempts"
        lc.refuse_reason = self._compute_refuse_reason(
            "max_attempts", last_invalid_status, last_errors)

    def _call_executor_with_span(
        self,
        lc: LoopContext,
        ctx: TurnContext,
        op_name: str,
        executor: Any,
        args: dict,
    ):
        """由 LC 显式开关 ops.exec 父 span，executor 内部可直挂子 step node。"""
        span_id = trace_store.begin_span(
            "ops.exec", kind="action",
            in_={"step": lc.exec_step, "op": op_name, "args": dict(args)},
        )
        t0 = time.perf_counter()
        closed = False
        try:
            view = ReadOnlyTurnView.from_turn(ctx, exec_step=lc.exec_step)
            result = executor(view, args)
        except Exception as exc:  # noqa: BLE001
            ms = int((time.perf_counter() - t0) * 1000)
            exc_name = type(exc).__name__
            self.logger.warning("[OpsLoop] executor raised: %s", exc_name)
            trace_store.end_span(
                span_id, status="error", by="executor_error",
                out={"error": exc_name}, ms=ms,
            )
            closed = True
            return OpError(code="executor_error", message="工具执行异常",
                           retryable=False)
        finally:
            if not closed:
                # 仅在未走到正常闭合（如 BaseException 中断）时保底弹出 span。
                ms = int((time.perf_counter() - t0) * 1000)
                if "result" not in locals():
                    trace_store.end_span(
                        span_id, status="error", by="aborted", ms=ms)
                    closed = True

        ms = int((time.perf_counter() - t0) * 1000)
        if isinstance(result, OpReply):
            compact = _compact_exec_trace(result.trace)
            out = {"need_llm": bool(result.need_llm), **compact}
            span_status = "degraded" if compact.get("rerank_degraded") else "ok"
            trace_store.end_span(span_id, status=span_status, out=out, ms=ms)
            closed = True
            return result
        if isinstance(result, OpError):
            span_status = "degraded" if result.retryable else "error"
            trace_store.end_span(
                span_id, status=span_status, by=result.code,
                out={"retryable": bool(result.retryable)}, ms=ms,
            )
            closed = True
            return result
        trace_store.end_span(
            span_id, status="error", by="invalid_result",
            out={"type": type(result).__name__}, ms=ms,
        )
        closed = True
        return result

    def _stage_op_reply(self, lc: LoopContext, reply: OpReply,
                        op_name: str, args: dict) -> None:
        if reply.behavior:
            lc.behavior = reply.behavior
        if reply.behavior_detail:
            lc.behavior_detail = dict(reply.behavior_detail)
        lc.last_outcome = "reply"
        raw_trace = reply.trace if isinstance(reply.trace, dict) else {}
        evidence = raw_trace.get("evidence")
        if isinstance(evidence, list) and evidence:
            lc.staged_evidence = _merge_evidence(lc.staged_evidence, evidence)
            lc.staged_citations = [
                str(e.get("cid")) for e in lc.staged_evidence if e.get("cid")
            ]
        retrieval_result = raw_trace.get("retrieval_result")
        if isinstance(retrieval_result, dict) and retrieval_result:
            lc.staged_retrieval_result = dict(retrieval_result)
        compact = _compact_exec_trace(raw_trace)
        lc.exec_traces.append({
            "step": lc.exec_step,
            "op": op_name,
            "args": dict(args),
            "outcome": "reply",
            "need_llm": bool(reply.need_llm),
            **compact,
        })

    @staticmethod
    def _emit_llm_calls(outcome: LoopOutcome | None, seq: int,
                        trace_status: str, errors: list[str]) -> int:
        if outcome is None:
            return seq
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
    def _settle_to_tc(ctx: TurnContext, loop_result: LoopResult) -> None:
        if loop_result.decision is not None:
            ctx.apply_decision(loop_result.decision, loop_result.validation)
            return
        if loop_result.direct_answer is not None:
            ctx.direct_answer = dict(loop_result.direct_answer)
        if loop_result.staged_evidence:
            ctx.evidence = [dict(e) for e in loop_result.staged_evidence]
            ctx.citations = list(loop_result.staged_citations)
            ctx.selected_chunks = [dict(e) for e in loop_result.staged_evidence]
        if loop_result.staged_retrieval_result:
            ctx.retrieval_result = dict(loop_result.staged_retrieval_result)

    @staticmethod
    def _settle_failure_to_tc(ctx: TurnContext, loop_result: LoopResult) -> None:
        if loop_result.validation:
            ctx.validation = dict(loop_result.validation)
        ctx.direct_answer = {"text": REFUSE_REPLY, "citations": []}

    # ---- subclass hooks ----

    def _parse_and_validate_step(self, raw_text: str) -> ParsedLoopStep:
        raise NotImplementedError

    def _accept_terminal_in_lc(self, lc: LoopContext, attempt: int,
                               outcome: LoopOutcome,
                               parsed: ParsedLoopStep) -> None:
        raise NotImplementedError

    def _record_invalid_attempt(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome,
                                parsed: ParsedLoopStep, *,
                                op_name: str | None) -> None:
        raise NotImplementedError

    def _invalid_feedback(self, status: str, errors: list[str], attempt: int,
                          details: list[str], max_turns: int, *,
                          supports_direct_reply: bool = False) -> str:
        raise NotImplementedError

    def _mark_lc_aborted(self, lc: LoopContext, attempt: int,
                         outcome: LoopOutcome | None, *,
                         op_name: str | None) -> None:
        raise NotImplementedError

    def _mark_lc_provider_error(self, lc: LoopContext, attempt: int,
                                outcome: LoopOutcome, code: str, *,
                                op_name: str | None) -> None:
        raise NotImplementedError

    def _compute_refuse_reason(self, stop_reason: str, last_status: str,
                               errors: list[str]) -> str:
        raise NotImplementedError

    def _append_observation_messages(self, lc: LoopContext, raw_text: str,
                                     op_name: str, observation_text: str,
                                     next_attempt: int,
                                     max_turns: int, *,
                                     supports_direct_reply: bool = False) -> None:
        raise NotImplementedError

    def _append_op_error_messages(self, lc: LoopContext, raw_text: str,
                                  op_name: str, error: OpError,
                                  next_attempt: int, max_turns: int, *,
                                  supports_direct_reply: bool = False) -> None:
        raise NotImplementedError

    def _write_aborted_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        raise NotImplementedError

    def _write_success_trace(self, ctx: TurnContext, loop_result: LoopResult,
                             max_turns: int, *, op_name: str | None) -> None:
        raise NotImplementedError

    def _write_failure_trace(self, loop_result: LoopResult, max_turns: int, *,
                             op_name: str | None) -> None:
        raise NotImplementedError

    def _to_success_outcome(self, ctx: TurnContext,
                            loop_result: LoopResult) -> StageOutcome:
        raise NotImplementedError
