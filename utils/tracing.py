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

    def record_retrieval(self, data: dict) -> None: ...

    def record_chunks(self, ranked: list) -> None: ...

    def step(self, name: str, **fields) -> None: ...

    def route(self, name: str, **facts) -> None: ...

    def behavior(self, tag: str, detail: dict | None = None) -> None: ...

    def verify(self, checked: list, missing: list, action: str = "log",
               exempt: list | None = None, skipped: list | None = None,
               unchecked: list | None = None) -> None: ...

    def note_error(self, exc: BaseException) -> None: ...

    def begin_span(self, name: str, kind: str = "step",
                   parent: int | None = None, in_: dict | None = None): ...

    def end_span(self, span_id, status: str = "ok", by: str | None = None,
                 out: dict | None = None, ms: int | None = None) -> None: ...

    def model_price(self, **facts) -> None: ...


class NoopTracer:
    """无活跃 trace 时的无副作用兜底。"""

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

    def record_retrieval(self, data: dict) -> None:
        return None

    def record_chunks(self, ranked: list) -> None:
        return None

    def step(self, name: str, **fields) -> None:
        return None

    def route(self, name: str, **facts) -> None:
        return None

    def behavior(self, tag: str, detail: dict | None = None) -> None:
        return None

    def verify(self, checked: list, missing: list, action: str = "log",
               exempt: list | None = None, skipped: list | None = None,
               unchecked: list | None = None) -> None:
        return None

    def note_error(self, exc: BaseException) -> None:
        return None

    def begin_span(self, name: str, kind: str = "step",
                   parent: int | None = None, in_: dict | None = None):
        return None

    def end_span(self, span_id, status: str = "ok", by: str | None = None,
                 out: dict | None = None, ms: int | None = None) -> None:
        return None

    def model_price(self, **facts) -> None:
        return None


NOOP_TRACER = NoopTracer()


def accepts_kwarg(fn: Any, name: str) -> bool:
    """判断可调用对象是否接受指定关键字参数（兼容测试包装器）。"""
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
