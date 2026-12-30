"""LoopStage 公用的纯无状态机械辅助函数（不含基类或业务分支）。"""
from __future__ import annotations

from typing import Any, Callable

from context.builder import summarize_context
from context.loop_context import LoopContext
from provider.types import CallSpec, LoopOutcome
from trace import store as trace_store


def call_model_once(
    provider: Any,
    sc: Any,
    lc: LoopContext,
    call_spec: CallSpec,
    *,
    stage: str,
    attempt: int,
    op: str | None = None,
    query: str | None = None,
    stop_check: Callable[[], bool] | None = None,
) -> tuple[LoopOutcome | None, str | None]:
    """记录本轮 context 摘要并执行一次 provider.run，返回 (outcome, fail_code)。"""
    trace_store.record_context(summarize_context(
        call_spec.system, lc.messages,
        stage=stage, attempt=attempt,
        base_summary=sc.summary, op=op,
    ))
    log_meta = {
        "session_id": lc.session_id,
        "turn_index": lc.turn_index,
        "trace_index": lc.trace_index,
        "query": str(query or ""),
        "loop_id": lc.loop_id,
    }
    outcome: LoopOutcome = provider.run(
        call_spec, lc.messages, log_meta=log_meta,
        stop_check=stop_check)
    if outcome.model:
        lc.last_model = outcome.model
    if outcome.aborted or (callable(stop_check) and stop_check()):
        return outcome, "aborted"
    if not outcome.ok:
        return outcome, outcome.error or "provider_error"
    return outcome, None


def emit_llm_calls(outcome: LoopOutcome | None, seq: int,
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


def fail_lc(
    lc: LoopContext,
    stop_reason: str,
    *,
    refuse_reason: str | None = None,
    error: str | None = None,
    validation: dict | None = None,
) -> None:
    lc.stop_reason = stop_reason
    lc.error = error if error is not None else stop_reason
    lc.refuse_reason = (
        refuse_reason if refuse_reason is not None else stop_reason
    )
    if validation is not None:
        lc.artifacts["validation"] = dict(validation)
