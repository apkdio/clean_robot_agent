"""窄接口 Tracer 协议与 NoopTracer；service / retrieval 仅依赖此接口，不直连 trace.store。"""
from __future__ import annotations

import inspect
from typing import Any, Protocol


class Tracer(Protocol):
    def node(
        self,
        name: str,
        status: str = "ok",
        by: str | None = None,
        in_: dict | None = None,
        out: dict | None = None,
        kind: str = "step",
    ) -> None: ...

    def add_ms(self, name: str, started_at: float) -> None: ...

    def record_retrieval(
        self, data: dict, *, upsert_step: int | None = None,
    ) -> None: ...

    def record_chunks(
        self,
        step: int,
        phase: str = "retrieval",
        query: str = "",
        domain: str | None = None,
        tool: str = "search",
        candidates: list | None = None,
        full_kb: bool = False,
    ) -> dict: ...


class NoopTracer:
    """无副作用兜底 tracer：脱离主链路或未开启 trace 时使用。"""

    def node(
        self,
        name: str,
        status: str = "ok",
        by: str | None = None,
        in_: dict | None = None,
        out: dict | None = None,
        kind: str = "step",
    ) -> None:
        return None

    def add_ms(self, name: str, started_at: float) -> None:
        return None

    def record_retrieval(
        self, data: dict, *, upsert_step: int | None = None,
    ) -> None:
        return None

    def record_chunks(
        self,
        step: int,
        phase: str = "retrieval",
        query: str = "",
        domain: str | None = None,
        tool: str = "search",
        candidates: list | None = None,
        full_kb: bool = False,
    ) -> dict:
        return {}


NOOP_TRACER = NoopTracer()


def default_tracer() -> Tracer:
    """默认 tracer：当前线程有活跃 turn 时写入该 turn，否则等价于 NoopTracer。"""
    try:
        from trace import store as trace_store
        return trace_store.active_tracer()
    except Exception:  # noqa: BLE001
        return NOOP_TRACER


def ensure_tracer(tracer: Any = None) -> Tracer:
    return tracer if tracer is not None else default_tracer()


def tracer_from_ctx(ctx: Any) -> Tracer:
    injected = getattr(ctx, "tracer", None) if ctx is not None else None
    return injected if injected is not None else default_tracer()


def accepts_kwarg(fn: Any, name: str) -> bool:
    """判断可调用对象（含 mock side_effect 包装）是否接受指定关键字参数。"""
    target = getattr(fn, "side_effect", None)
    if callable(target):
        fn = target
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name
        for param in sig.parameters.values()
    )
