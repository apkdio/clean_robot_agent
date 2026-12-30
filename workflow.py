"""单轮 workflow 入口：起 trace、建 TurnContext、按 stage 序列执行并收尾。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Iterator

from context import store as session_store
from context.builder import append_message
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider
from provider.mock_client import build_mock_provider
from stages.decision_loop import DecisionLoopStage
from stages.contracts import TurnStopped
from stages.generation import GenerationStage
from stages.inject_guard import InjectGuard
from stages.ops_loop import OpsLoopStage
from stages.record_user import RecordUserGuard
from stages.runner import StageRunner
from stages.summary import SummaryStage
from trace import store as trace_store


@dataclass(frozen=True)
class WorkflowResult:
    session_id: str
    turn_index: int | None
    text: str
    aborted: bool = False
    trace_index: int | None = None
    trace_file: str = ""
    session_title: str = ""


def default_stages(*, message_sink=None, provider: Any = None,
                   ops_registry: Any = None,
                   chunk_delay_ms: int | None = None) -> tuple[Any, ...]:
    """注入提示词守卫 → 会话摘要 → 记录用户消息 → DecisionLoop → OpsLoop → 生成输出。"""
    sink = message_sink if message_sink is not None else session_store
    active_provider = provider if provider is not None else build_mock_provider()
    generation = (GenerationStage(chunk_delay_ms=chunk_delay_ms)
                  if chunk_delay_ms is not None else GenerationStage())
    return (
        InjectGuard(sink),
        SummaryStage(provider=active_provider, history_source=sink),
        RecordUserGuard(sink),
        DecisionLoopStage(provider=active_provider, history_source=sink),
        OpsLoopStage(provider=active_provider, history_source=sink,
                     registry=ops_registry),
        generation,
    )


def _last_user_query(message_sink: Any, session_id: str) -> str:
    fn = getattr(message_sink, "last_turn_user_text", None)
    if callable(fn):
        try:
            return str(fn(session_id) or "")
        except Exception:  # noqa: BLE001
            return ""
    get_recent = getattr(message_sink, "get_recent", None)
    if callable(get_recent):
        try:
            for row in reversed(list(get_recent(session_id) or [])):
                if isinstance(row, dict) and row.get("role") == "user":
                    return str(row.get("content") or "")
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _next_context_turn(message_sink: Any, session_id: str) -> int:
    fn = getattr(message_sink, "next_turn_index", None)
    if callable(fn):
        try:
            return int(fn(session_id))
        except Exception:  # noqa: BLE001
            pass
    last_fn = getattr(message_sink, "last_turn_index", None)
    if callable(last_fn):
        try:
            return int(last_fn(session_id)) + 1
        except Exception:  # noqa: BLE001
            pass
    return 1


def _rollback_turn(message_sink: Any, session_id: str) -> dict:
    fn = getattr(message_sink, "rollback_turn", None)
    if callable(fn):
        try:
            result = fn(session_id)
            return result if isinstance(result, dict) else {}
        except Exception:  # noqa: BLE001
            return {}
    legacy = getattr(message_sink, "rollback_last_user_message", None)
    if callable(legacy):
        try:
            legacy(session_id)
        except Exception:  # noqa: BLE001
            pass
    return {}


def _session_needs_title(message_sink: Any, session_id: str,
                         context_turn: int) -> bool:
    get_title = getattr(message_sink, "get_session_title", None)
    if callable(get_title):
        try:
            return not str(get_title(session_id) or "").strip()
        except Exception:  # noqa: BLE001
            pass
    return int(context_turn) == 1


class Workflow:
    """固定 stage 序列的单轮执行器；负责 trace 开闭、会话落盘与中断回滚。"""

    def __init__(self, stages: tuple[Any, ...] | list[Any] | None = None,
                 *, message_sink=None, provider: Any = None,
                 ops_registry: Any = None, stop_check=None):
        self.message_sink = message_sink if message_sink is not None else session_store
        self.stages = (tuple(stages) if stages is not None
                       else default_stages(message_sink=self.message_sink,
                                           provider=provider,
                                           ops_registry=ops_registry))
        self.stop_check = stop_check

    def _cleanup(self, session_id: str) -> None:
        cleanup = getattr(self.message_sink, "cleanup_interrupted_turn", None)
        if callable(cleanup):
            cleanup(session_id)

    def _append_assistant(self, session_id: str, text: str,
                          ctx: TurnContext | None = None) -> None:
        if not text:
            return
        if ctx is not None:
            append_message(self.message_sink, session_id, "assistant", text,
                           **ctx.message_meta())
        else:
            append_message(self.message_sink, session_id, "assistant", text)

    def _run_iter(
        self,
        session_id: str,
        query: str,
        *,
        turn_index: int | None = None,
        persist_assistant: bool = True,
        retry: bool = False,
        stop_check=None,
        state_out: dict | None = None,
    ) -> Iterator[str]:
        self._cleanup(session_id)
        retry_applied = False
        rolled_trace_indices: list[int] = []
        context_turn = int(turn_index) if turn_index is not None else None
        if retry and _last_user_query(self.message_sink, session_id).strip() == str(query or "").strip():
            rolled = _rollback_turn(self.message_sink, session_id)
            if rolled:
                retry_applied = True
                rolled_trace_indices = [
                    int(v) for v in (rolled.get("trace_indices") or [])
                    if isinstance(v, int) and not isinstance(v, bool)
                ]
                context_turn = int(rolled.get("turn_index") or
                                   _next_context_turn(self.message_sink, session_id))
        if context_turn is None:
            context_turn = _next_context_turn(self.message_sink, session_id)

        turn = trace_store.begin_turn(
            session_id, query,
            retry=True if retry else None,
            context_turn_index=context_turn)
        trace_index = turn.get("trace_index", turn.get("turn_index"))
        trace_file = turn.get("trace_file") or ""
        trace_indices = sorted(
            set(trace_store.trace_indices_for_context(
                session_id, context_turn, current_trace_index=trace_index))
            | set(rolled_trace_indices)
        )
        active_stop = stop_check if stop_check is not None else self.stop_check
        need_title = _session_needs_title(
            self.message_sink, session_id, context_turn)
        ctx = TurnContext.from_query(
            session_id, query,
            turn_index=context_turn,
            trace_index=trace_index,
            trace_indices=trace_indices,
            trace_file=trace_file,
            retry=retry_applied,
            need_session_title=need_title,
            stop_check=active_stop)
        if state_out is not None:
            state_out.update({
                "turn_index": ctx.turn_index,
                "trace_index": ctx.trace_index,
                "trace_indices": list(ctx.trace_indices),
                "trace_file": ctx.trace_file,
                "retry": bool(ctx.retry),
                "session_title": "",
                "aborted": True,
            })
        pieces: list[str] = []
        aborted = True
        stage_iter = None
        try:
            stage_iter = StageRunner(self.stages).iter_run(ctx)
            try:
                for piece in stage_iter:
                    if piece:
                        pieces.append(piece)
                        yield piece
            except TurnStopped:
                return
            if persist_assistant:
                self._append_assistant(session_id, "".join(pieces), ctx=ctx)
            aborted = False
            if state_out is not None:
                state_out["session_title"] = ctx.session_title
                state_out["aborted"] = False
        finally:
            close = getattr(stage_iter, "close", None)
            if callable(close):
                close()
            if aborted or persist_assistant:
                self._cleanup(session_id)
            trace_store.end_turn(aborted=aborted, reply="".join(pieces))

    def run(self, session_id: str, query: str, *, turn_index: int | None = None,
            persist_assistant: bool = True,
            retry: bool = False, stop_check=None) -> WorkflowResult:
        state: dict = {}
        pieces = list(self._run_iter(
            session_id, query, turn_index=turn_index,
            persist_assistant=persist_assistant, retry=retry,
            stop_check=stop_check, state_out=state,
        ))
        aborted = bool(state.get("aborted"))
        return WorkflowResult(
            session_id=session_id,
            turn_index=state.get("turn_index"),
            text="" if aborted else "".join(pieces),
            aborted=aborted,
            trace_index=state.get("trace_index"),
            trace_file=state.get("trace_file") or "",
            session_title=state.get("session_title") or "",
        )

    def iter_run(self, session_id: str, query: str, *, turn_index: int | None = None,
                 persist_assistant: bool = True,
                 retry: bool = False, stop_check=None,
                 state_out: dict | None = None) -> Iterator[str]:
        return self._run_iter(
            session_id, query, turn_index=turn_index,
            persist_assistant=persist_assistant, retry=retry,
            stop_check=stop_check, state_out=state_out,
        )


def build_workflow(*, message_sink=None, provider: Any = None,
                   ops_registry: Any = None, stop_check=None) -> Workflow:
    return Workflow(default_stages(message_sink=message_sink, provider=provider,
                                   ops_registry=ops_registry),
                    message_sink=message_sink, stop_check=stop_check)


def run_turn(session_id: str, query: str, *, message_sink=None,
             provider: Any = None, ops_registry: Any = None,
             turn_index: int | None = None,
             persist_assistant: bool = True,
             retry: bool = False, stop_check=None) -> WorkflowResult:
    return build_workflow(message_sink=message_sink, provider=provider,
                          ops_registry=ops_registry).run(
        session_id, query, turn_index=turn_index,
        persist_assistant=persist_assistant, retry=retry,
        stop_check=stop_check)


def iter_run_turn(session_id: str, query: str, *, message_sink=None,
                  provider: Any = None, ops_registry: Any = None,
                  turn_index: int | None = None,
                  persist_assistant: bool = True,
                  retry: bool = False, stop_check=None,
                  state_out: dict | None = None) -> Iterator[str]:
    return build_workflow(message_sink=message_sink, provider=provider,
                          ops_registry=ops_registry).iter_run(
        session_id, query, turn_index=turn_index,
        persist_assistant=persist_assistant, retry=retry,
        stop_check=stop_check, state_out=state_out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="workflow")
    parser.add_argument("--session", default="cli")
    parser.add_argument("--query", required=True)
    parser.add_argument("--provider", choices=("mock", "real"), default="mock")
    args = parser.parse_args(argv)
    provider = LoopProvider() if args.provider == "real" else None
    result = run_turn(args.session, args.query, provider=provider)
    print("turn=%s text=%s" % (
        result.turn_index, result.text if result.text else "(no stage reply)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
