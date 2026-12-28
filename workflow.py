"""单轮 workflow 入口：起 trace、建 TurnContext、按 stage 序列执行并收尾。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Iterator

from context import store as session_store
from context.turn_context import TurnContext
from provider.loop_provider import LoopProvider
from provider.mock_client import build_mock_provider
from stages.decision_loop import DecisionLoopStage
from stages.contracts import TurnStopped
from stages.generation import GenerationStage
from stages.guards import InjectGuard, RecordUserGuard, _append_message
from stages.ops_loop import OpsLoopStage
from stages.runner import StageRunner, StageSpec
from trace import store as trace_store


@dataclass(frozen=True)
class WorkflowResult:
    session_id: str
    turn_index: int | None
    text: str
    aborted: bool = False


def default_stages(*, message_sink=None, provider: Any = None,
                   ops_registry: Any = None) -> tuple[StageSpec, ...]:
    """当前 MVP 链：注入守卫 → 记录用户消息 → 主 DecisionLoop → OpsLoop → 生成输出。"""
    sink = message_sink if message_sink is not None else session_store
    active_provider = provider if provider is not None else build_mock_provider()
    return (
        StageSpec("inject_guard", "stage.inject_guard", InjectGuard(sink)),
        StageSpec("record_user", "stage.record_user", RecordUserGuard(sink)),
        StageSpec("decision_loop", "stage.decision_loop",
                  DecisionLoopStage(provider=active_provider, history_source=sink)),
        StageSpec("ops_loop", "stage.ops_loop",
                  OpsLoopStage(provider=active_provider, history_source=sink,
                               registry=ops_registry)),
        StageSpec("generation", "stage.generate", GenerationStage()),
    )


class Workflow:
    """固定 stage 序列的单轮执行器；负责 trace 开闭、会话落盘与中断回滚。"""

    def __init__(self, stages: tuple[StageSpec, ...] | list[StageSpec] | None = None,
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

    def _append_assistant(self, session_id: str, text: str) -> None:
        if text:
            _append_message(self.message_sink, session_id, "assistant", text)

    def run(self, session_id: str, query: str, *, turn_index: int | None = None,
            persist_assistant: bool = True,
            retry: bool = False, stop_check=None) -> WorkflowResult:
        self._cleanup(session_id)
        trace_store.begin_turn(session_id, query, turn_index=turn_index,
                               retry=True if retry else None)
        anchor = trace_store.current_turn()
        active_stop = stop_check if stop_check is not None else self.stop_check
        ctx = TurnContext.from_query(session_id, query,
                                     turn_index=anchor.get("turn_index"),
                                     stop_check=active_stop)
        pieces: list[str] = []
        aborted = True
        try:
            stage_iter = StageRunner(self.stages).iter_run(ctx)
            try:
                for piece in stage_iter:
                    if piece:
                        pieces.append(piece)
            except TurnStopped:
                return WorkflowResult(session_id=session_id,
                                      turn_index=ctx.turn_index,
                                      text="", aborted=True)
            finally:
                close = getattr(stage_iter, "close", None)
                if callable(close):
                    close()
            text = "".join(pieces)
            if persist_assistant:
                self._append_assistant(session_id, text)
            aborted = False
            return WorkflowResult(session_id=session_id,
                                  turn_index=ctx.turn_index,
                                  text=text)
        finally:
            if aborted or persist_assistant:
                self._cleanup(session_id)
            trace_store.end_turn(aborted=aborted, reply="".join(pieces))

    def iter_run(self, session_id: str, query: str, *, turn_index: int | None = None,
                 persist_assistant: bool = True,
                 retry: bool = False, stop_check=None) -> Iterator[str]:
        self._cleanup(session_id)
        trace_store.begin_turn(session_id, query, turn_index=turn_index,
                               retry=True if retry else None)
        anchor = trace_store.current_turn()
        active_stop = stop_check if stop_check is not None else self.stop_check
        ctx = TurnContext.from_query(session_id, query,
                                     turn_index=anchor.get("turn_index"),
                                     stop_check=active_stop)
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
                self._append_assistant(session_id, "".join(pieces))
            aborted = False
        finally:
            close = getattr(stage_iter, "close", None)
            if callable(close):
                close()
            if aborted or persist_assistant:
                self._cleanup(session_id)
            trace_store.end_turn(aborted=aborted, reply="".join(pieces))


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
                  retry: bool = False, stop_check=None) -> Iterator[str]:
    return build_workflow(message_sink=message_sink, provider=provider,
                          ops_registry=ops_registry).iter_run(
        session_id, query, turn_index=turn_index,
        persist_assistant=persist_assistant, retry=retry,
        stop_check=stop_check)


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
