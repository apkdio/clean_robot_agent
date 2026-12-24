"""最外层会话服务：锁、停止、流式事件、回滚、标题与 meta。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal

from common.logging import get_logger
from context import store as session_store
from workflow import iter_run_turn

logger = get_logger("service.chat_service")

_STOP_TTL = 120
_stop_flags: dict[str, Any] = {}
_stop_lock = threading.Lock()

_held_locks: set[str] = set()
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
    with _stop_lock:
        _stop_flags[str(session_id)] = time.time() + _STOP_TTL


def is_stopped(session_id: str) -> bool:
    key = str(session_id)
    with _stop_lock:
        value = _stop_flags.get(key)
        if value is None:
            return False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value <= time.time():
                _stop_flags.pop(key, None)
                return False
        return bool(value)


def clear_stop(session_id: str) -> None:
    with _stop_lock:
        _stop_flags.pop(str(session_id), None)


def make_stop_probe(session_id: str, min_interval: float = 0.15) -> Callable[[], bool]:
    """节流停止探测：流式循环每个 chunk 查一次。"""
    last = [0.0]

    def probe() -> bool:
        now = time.monotonic()
        if now - last[0] >= min_interval:
            last[0] = now
            return is_stopped(session_id)
        return False

    return probe


def acquire_turn_lock(session_id: str) -> bool:
    key = str(session_id)
    with _locks_guard:
        if key in _held_locks:
            return False
        _held_locks.add(key)
        return True


def release_turn_lock(session_id: str) -> None:
    with _locks_guard:
        _held_locks.discard(str(session_id))


def _rollback_user(session_id: str) -> None:
    try:
        session_store.cleanup_interrupted_turn(session_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] rollback user failed: %s", exc)


def generate_session_title(query: str) -> str:
    """当前独立项目默认用 query 截断作为标题，不额外发起标题模型请求。"""
    return (str(query or "").strip()[:20] or "新会话")


def _finish_turn(session_id: str, query: str, answer: str) -> dict:
    """正常收尾：assistant 落盘、首轮生成标题、返回 meta。"""
    from trace import read as trace_read

    session_store.append_message(session_id, "assistant", answer)
    try:
        if not session_store.get_session_title(session_id):
            session_store.set_session_title(session_id, generate_session_title(query))
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] set title failed: %s", exc)
    meta: dict[str, Any] = {"branch": "", "anchor": None}
    try:
        turn = trace_read.find_turn(session_id, query) or {}
        meta = {
            "branch": turn.get("branch") or "",
            "anchor": {
                "date": turn.get("date"),
                "turn_index": turn.get("turn_index"),
            } if turn else None,
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("[ChatService] build meta failed: %s", exc)
    return meta


def _default_ask_stream(request: ChatRequest, *,
                        provider: Any = None, message_sink: Any = None,
                        ops_registry: Any = None, stop_check=None):
    # Workflow 负责记录 user、stage/trace 与中断回滚；assistant 由 _finish_turn 统一落盘。
    return iter_run_turn(
        request.session_id, request.query,
        provider=provider, message_sink=message_sink,
        ops_registry=ops_registry, persist_assistant=False,
        retry=request.retry,
    )


def _rollback_retry_if_same_query(session_id: str, query: str) -> None:
    """保留外层「重新回答」语义：上一轮 user 与本次 query 相同时先回滚上一轮。"""
    try:
        rows = session_store.get_recent(session_id)
    except Exception:  # noqa: BLE001
        return
    for row in reversed(rows or []):
        if row.get("role") == "user":
            if str(row.get("content") or "").strip() == str(query or "").strip():
                session_store.rollback_last_user_message(session_id)
            break


def stream_turn(request: ChatRequest, ask_stream_func=None, *,
                provider: Any = None, message_sink: Any = None,
                ops_registry: Any = None) -> Iterator[TurnEvent]:
    """跑完一轮问答并产出统一 TurnEvent。

    调用方需先 acquire_turn_lock；停止/异常/断连在这里统一回滚与清理。
    """
    if ask_stream_func is None:
        def ask_stream_func(req, **kwargs):
            return _default_ask_stream(
                req, provider=provider, message_sink=message_sink,
                ops_registry=ops_registry, **kwargs)

    sid = request.session_id
    probe = make_stop_probe(sid)
    parts: list[str] = []
    completed = False
    stopped = False
    stream = None
    try:
        _rollback_user(sid)
        if request.retry:
            _rollback_retry_if_same_query(sid, request.query)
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
            _rollback_user(sid)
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
            _rollback_user(sid)
            yield TurnEvent(kind="stopped")
            completed = True
            return
        meta = _finish_turn(sid, request.query, "".join(parts))
        yield TurnEvent(kind="meta", meta=meta)
        yield TurnEvent(kind="done")
        completed = True
    finally:
        if not completed:
            _rollback_user(sid)
        clear_stop(sid)
