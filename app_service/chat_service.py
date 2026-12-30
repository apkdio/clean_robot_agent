"""最外层会话服务：锁、停止、流式事件、回滚、标题与 meta。"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal

from common.logging import get_logger
from context import store as session_store
from workflow import iter_run_turn

logger = get_logger("app_service.chat_service")

_stop_flags: dict[str, float] = {}
_stop_lock = threading.Lock()

_DEFAULT_LOCK_TTL_SECONDS = 600.0
_held_locks: dict[str, dict[str, Any]] = {}
_locks_guard = threading.Lock()

_EVENT_KINDS = ("delta", "error", "stopped", "meta", "done")


@dataclass(frozen=True)
class ChatRequest:
    query: str
    session_id: str
    retry: bool = False

    def __post_init__(self):
        if not isinstance(self.query, str) or not self.query.strip():
            raise ValueError("query 必须是非空字符串")
        if not isinstance(self.session_id, str) or not self.session_id.strip():
            raise ValueError("session_id 必须是非空字符串")
        if not isinstance(self.retry, bool):
            raise ValueError("retry 必须是 bool")


@dataclass(frozen=True)
class TurnEvent:
    """一轮对话交付事件；kind 是闭集。"""

    kind: Literal["delta", "error", "stopped", "meta", "done"]
    text: str = ""
    meta: dict | None = None

    def __post_init__(self):
        if self.kind not in _EVENT_KINDS:
            raise ValueError("TurnEvent.kind 不在闭集内：%r" % (self.kind,))
        if not isinstance(self.text, str):
            raise ValueError("TurnEvent.text 必须是 str")
        if self.kind in ("delta", "error") and not self.text:
            raise ValueError("%s 事件必须带 text" % self.kind)
        if self.kind == "meta" and not isinstance(self.meta, dict):
            raise ValueError("meta 事件必须带 dict meta")


def set_stop(session_id: str) -> None:
    # 停止状态按 turn 生命周期由 clear_stop / SSE 收尾清理，不按固定 TTL 过期。
    with _stop_lock:
        _stop_flags[str(session_id)] = time.monotonic()


def is_stopped(session_id: str) -> bool:
    with _stop_lock:
        return str(session_id) in _stop_flags


def clear_stop(session_id: str) -> None:
    with _stop_lock:
        _stop_flags.pop(str(session_id), None)


def make_stop_probe(session_id: str, min_interval: float = 0.0) -> Callable[[], bool]:
    """停止探测；默认每次检查，传入正数 min_interval 时做节流。"""
    last = [0.0]

    def probe() -> bool:
        now = time.monotonic()
        if min_interval <= 0 or now - last[0] >= min_interval:
            last[0] = now
            return is_stopped(session_id)
        return False

    return probe


def acquire_turn_lock_lease(session_id: str, *,
                            ttl_seconds: float | None = None) -> str | None:
    """获取带租约的会话锁，返回本次持有 token；已被未过期占用时返回 None。"""
    key = str(session_id)
    now = time.monotonic()
    ttl = (_DEFAULT_LOCK_TTL_SECONDS if ttl_seconds is None
           else float(ttl_seconds))
    with _locks_guard:
        entry = _held_locks.get(key)
        if entry is not None and entry["expires_at"] > now:
            return None
        token = uuid.uuid4().hex
        _held_locks[key] = {
            "token": token,
            "acquired_at": now,
            "expires_at": now + ttl,
        }
        return token


def acquire_turn_lock(session_id: str, *,
                      ttl_seconds: float | None = None) -> bool:
    return acquire_turn_lock_lease(session_id, ttl_seconds=ttl_seconds) is not None


def refresh_turn_lock(session_id: str, token: str | None = None, *,
                      ttl_seconds: float | None = None) -> bool:
    key = str(session_id)
    now = time.monotonic()
    ttl = (_DEFAULT_LOCK_TTL_SECONDS if ttl_seconds is None
           else float(ttl_seconds))
    with _locks_guard:
        entry = _held_locks.get(key)
        if entry is None:
            return False
        if token is not None and entry.get("token") != token:
            return False
        if entry["expires_at"] <= now:
            return False
        entry["expires_at"] = now + ttl
        return True


def release_turn_lock(session_id: str, token: str | None = None) -> None:
    key = str(session_id)
    with _locks_guard:
        entry = _held_locks.get(key)
        if entry is None:
            return
        if token is not None and entry.get("token") != token:
            return
        _held_locks.pop(key, None)


def _rollback_user(session_id: str, sink: Any = None) -> None:
    target = sink if sink is not None else session_store
    cleanup = getattr(target, "cleanup_interrupted_turn", None)
    if not callable(cleanup):
        return
    try:
        cleanup(session_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] rollback user failed: %s", exc)


def generate_session_title(query: str) -> str:
    """未由 DecisionLoop 产出标题时的兜底：使用 query 截断。"""
    return (str(query or "").strip()[:20] or "新会话")


def _finish_turn(session_id: str, query: str, answer: str,
                 sink: Any = None, state: dict | None = None) -> dict:
    """正常收尾：assistant 落盘、首轮生成标题、返回 meta（trace_file + trace_index）。"""
    target = sink if sink is not None else session_store
    meta_fields: dict[str, Any] = {}
    if isinstance(state, dict) and state:
        if state.get("turn_index") is not None:
            meta_fields["turn_index"] = state["turn_index"]
        if state.get("trace_file"):
            meta_fields["trace_file"] = state["trace_file"]
        trace_indices = state.get("trace_indices")
        if trace_indices:
            meta_fields["trace_index"] = list(trace_indices)
        elif state.get("trace_index") is not None:
            meta_fields["trace_index"] = [state["trace_index"]]
        if state.get("retry"):
            meta_fields["retry"] = True
    if hasattr(target, "append_message"):
        target.append_message(session_id, "assistant", answer, **meta_fields)
    try:
        get_title = getattr(target, "get_session_title", None)
        set_title = getattr(target, "set_session_title", None)
        if callable(get_title) and callable(set_title) and not get_title(session_id):
            title = ""
            if isinstance(state, dict):
                title = str(state.get("session_title") or "").strip()
            set_title(session_id, title or generate_session_title(query))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] set title failed: %s", exc)
    meta: dict[str, Any] = {"branch": "", "anchor": None}
    try:
        from trace import store as trace_store
        meta = trace_store.last_turn_meta(session_id) or meta
        if not meta.get("anchor") and isinstance(state, dict) and state.get("trace_index") is not None:
            meta = {
                "branch": "",
                "anchor": {
                    "trace_file": state.get("trace_file") or "",
                    "trace_index": state.get("trace_index"),
                },
            }
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] build meta failed: %s", exc)
    return meta


def _default_ask_stream(request: ChatRequest, *,
                        provider: Any = None, message_sink: Any = None,
                        ops_registry: Any = None, stop_check=None,
                        state_out: dict | None = None):
    # Workflow 负责记录 user、stage/trace 与中断回滚；assistant 由 _finish_turn 统一落盘。
    return iter_run_turn(
        request.session_id, request.query,
        provider=provider, message_sink=message_sink,
        ops_registry=ops_registry, persist_assistant=False,
        retry=request.retry, stop_check=stop_check, state_out=state_out,
    )


def stream_turn(request: ChatRequest, ask_stream_func=None, *,
                provider: Any = None, message_sink: Any = None,
                ops_registry: Any = None) -> Iterator[TurnEvent]:
    """跑完一轮问答并产出统一 TurnEvent。

    调用方需先 acquire_turn_lock_lease（或兼容的 acquire_turn_lock）；
    停止/异常/断连在这里统一回滚与清理。
    """
    state: dict = {}
    if ask_stream_func is None:
        def ask_stream_func(req, **kwargs):
            return _default_ask_stream(
                req, provider=provider, message_sink=message_sink,
                ops_registry=ops_registry, state_out=state, **kwargs)

    sid = request.session_id
    sink = message_sink if message_sink is not None else session_store
    probe = make_stop_probe(sid)
    parts: list[str] = []
    completed = False
    stopped = False
    stream = None
    try:
        _rollback_user(sid, sink)
        try:
            stream = ask_stream_func(request, stop_check=probe)
            for chunk in stream:
                if probe():
                    stopped = True
                    break
                parts.append(chunk)
                yield TurnEvent(kind="delta", text=chunk)
            if not stopped and is_stopped(sid):
                stopped = True
        except Exception as exc:  # noqa: BLE001
            logger.error("[ChatService] turn failed: %s", exc)
            _rollback_user(sid, sink)
            yield TurnEvent(kind="error", text="生成失败，请重试")
            yield TurnEvent(kind="done")
            completed = True
            return
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass
        if stopped:
            _rollback_user(sid, sink)
            yield TurnEvent(kind="stopped")
            completed = True
            return
        try:
            meta = _finish_turn(sid, request.query, "".join(parts), sink, state=state)
        except Exception as exc:  # noqa: BLE001
            logger.error("[ChatService] finish turn failed: %s", exc)
            _rollback_user(sid, sink)
            yield TurnEvent(kind="error", text="生成失败，请重试")
            yield TurnEvent(kind="done")
            completed = True
            return
        yield TurnEvent(kind="meta", meta=meta)
        yield TurnEvent(kind="done")
        completed = True
    finally:
        if not completed:
            _rollback_user(sid, sink)
        clear_stop(sid)
