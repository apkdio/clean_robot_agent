"""Tracer 的运行期绑定入口；允许 mapper/service 读取当前活跃 turn，utils 层不反向依赖 mapper。"""
from __future__ import annotations

from typing import Any

from utils.tracing import NOOP_TRACER, Tracer


def default_tracer() -> Tracer:
    try:
        from mapper import trace_store
        return trace_store.active_tracer()
    except Exception:  # noqa: BLE001
        return NOOP_TRACER


def ensure_tracer(tracer: Any = None) -> Tracer:
    return tracer if tracer is not None else default_tracer()


def tracer_from_ctx(ctx: Any) -> Tracer:
    injected = getattr(ctx, "tracer", None) if ctx is not None else None
    return injected if injected is not None else default_tracer()
