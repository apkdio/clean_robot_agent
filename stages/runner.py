"""固定 Stage 序列执行器：trace span、前向 handoff、prefix 与流式出口。"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from context.turn_context import TurnContext
from stages.contracts import Continue, Finish, Handoff, StageOutcome, TurnStopped
from trace import store as trace_store


@dataclass(frozen=True)
class StageSpec:
    id: str
    node: str
    fn: Callable[[TurnContext], StageOutcome]


def as_stage_spec(stage: Any) -> StageSpec:
    """把带 stage_id/trace_node 的可调用 Stage 对象或 StageSpec 统一转为 StageSpec。"""
    if isinstance(stage, StageSpec):
        return stage
    stage_id = getattr(stage, "stage_id", None)
    trace_node = getattr(stage, "trace_node", None)
    if (not callable(stage)
            or not isinstance(stage_id, str) or not stage_id.strip()
            or not isinstance(trace_node, str) or not trace_node.strip()):
        raise TypeError(
            "Stage 必须提供非空 stage_id、trace_node 并可调用，或使用 StageSpec 包装：%r"
            % (stage,)
        )
    return StageSpec(stage_id.strip(), trace_node.strip(), stage)


def _ctx_mark(ctx: TurnContext) -> str:
    return repr(ctx.snapshot())


def _stage_acted(outcome: StageOutcome, changed: bool) -> bool:
    return (isinstance(outcome, Finish) or bool(outcome.prefix)
            or outcome.handoff is not None
            or bool(getattr(outcome, "acted", False)) or changed)


def _stage_out(outcome: StageOutcome | None, acted: bool,
               stream_completed: bool | None = None,
               error: BaseException | None = None) -> dict:
    if outcome is None:
        out = {"result": "error", "acted": bool(acted)}
    elif isinstance(outcome, Continue):
        out = {"result": "continue", "prefix_chars": len(outcome.prefix),
               "acted": bool(acted)}
        if isinstance(outcome.handoff, Handoff):
            out["handoff"] = outcome.handoff.target
    else:
        out = {"result": "finish", "prefix_chars": len(outcome.prefix),
               "text_chars": len(outcome.text or ""),
               "stream": bool(outcome.stream), "acted": bool(acted)}
        if stream_completed is not None:
            out["stream_completed"] = bool(stream_completed)
    if error is not None:
        out["error"] = type(error).__name__
    return out


def _record_stage(span_id, outcome: StageOutcome | None,
                  started: float, acted: bool,
                  stream_completed: bool | None = None,
                  error: BaseException | None = None) -> None:
    status = "error" if error is not None else (
        "hit" if isinstance(outcome, Finish) else ("ok" if acted else "skipped"))
    out = _stage_out(outcome, acted, stream_completed, error)
    if status == "skipped":
        out["by"] = "not_acted"
    trace_store.end_span(span_id, status=status,
                         ms=int((time.perf_counter() - started) * 1000), out=out)


def _stopped(ctx: TurnContext) -> bool:
    check = getattr(ctx, "stop_check", None)
    return bool(callable(check) and check())


def _record_stage_aborted(span_id, started: float, stage_id: str | None = None) -> None:
    out = {"result": "aborted"}
    if stage_id:
        out["stage"] = stage_id
    trace_store.end_span(span_id, status="degraded",
                         ms=int((time.perf_counter() - started) * 1000),
                         out=out)


class StageRunner:
    """按 Stage 顺序执行；handoff 只允许向前跳。"""

    def __init__(self, stages: tuple[Any, ...] | list[Any]):
        self.stages = tuple(as_stage_spec(stage) for stage in stages)

    def _index(self, target: str) -> int:
        for i, spec in enumerate(self.stages):
            if spec.id == target:
                return i
        raise ValueError("未知阶段跳转目标：%r" % target)

    def _skip(self, start: int, end: int, source: str) -> None:
        for spec in self.stages[start:end]:
            span_id = trace_store.begin_span(spec.node, kind="stage")
            trace_store.end_span(span_id, status="skipped", by="jump:%s" % source,
                                 out={"result": "skipped"})

    def iter_run(self, ctx: TurnContext) -> Iterator[str]:
        """产出 prefix / text / stream 片段；流消费完才关 stage span。"""
        i = 0
        while i < len(self.stages):
            if _stopped(ctx):
                raise TurnStopped()
            spec = self.stages[i]
            started = time.perf_counter()
            span_id = trace_store.begin_span(spec.node, kind="stage")
            before = _ctx_mark(ctx)
            try:
                outcome = spec.fn(ctx)
            except TurnStopped:
                _record_stage_aborted(span_id, started, spec.id)
                raise
            except Exception as exc:  # noqa: BLE001
                trace_store.note_error(exc)
                _record_stage(span_id, None, started, True, error=exc)
                raise
            if _stopped(ctx):
                _record_stage_aborted(span_id, started, spec.id)
                raise TurnStopped()
            if isinstance(outcome, Continue):
                _record_stage(span_id, outcome, started, _stage_acted(outcome, _ctx_mark(ctx) != before))
                if outcome.prefix:
                    yield outcome.prefix
                if outcome.handoff is not None:
                    target = self._index(outcome.handoff.target)
                    if target <= i:
                        raise ValueError("阶段只能向前跳：%s → %s" % (
                            spec.id, outcome.handoff.target))
                    self._skip(i + 1, target, spec.id)
                    i = target
                else:
                    i += 1
                continue
            if isinstance(outcome, Finish):
                acted = _stage_acted(outcome, _ctx_mark(ctx) != before)
                if outcome.stream is None:
                    _record_stage(span_id, outcome, started, acted)
                    if outcome.prefix:
                        yield outcome.prefix
                    if outcome.text:
                        yield outcome.text
                    return
                if outcome.prefix:
                    yield outcome.prefix
                if outcome.text:
                    yield outcome.text
                completed = False
                failed = False
                stopped_stream = False
                stream_iter = outcome.stream
                try:
                    for piece in stream_iter:
                        if _stopped(ctx):
                            stopped_stream = True
                            raise TurnStopped()
                        yield piece
                    completed = True
                except TurnStopped:
                    stopped_stream = True
                    raise
                except Exception as exc:  # noqa: BLE001
                    failed = True
                    trace_store.note_error(exc)
                    _record_stage(span_id, outcome, started, acted, error=exc)
                    raise
                finally:
                    close = getattr(stream_iter, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:  # noqa: BLE001
                            pass
                    if not failed:
                        if stopped_stream:
                            _record_stage_aborted(span_id, started, spec.id)
                        else:
                            _record_stage(span_id, outcome, started, acted, stream_completed=completed)
                return
            error = TypeError("阶段返回了未知 outcome：%r" % (outcome,))
            trace_store.note_error(error)
            _record_stage(span_id, None, started, True, error=error)
            raise error

    def run(self, ctx: TurnContext) -> str:
        return "".join(self.iter_run(ctx))
