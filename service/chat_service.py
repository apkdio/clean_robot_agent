"""一轮对话的生命周期：锁、停止、上下文收尾、标题与 meta。

webapp 只负责 HTTP/SSE 序列化；本模块产出的 TurnEvent 是统一交付事件。
"""
from __future__ import annotations

import time
from typing import Callable, Iterator

from utils.dto.request import ChatRequest
from utils.dto.transport import TurnEvent
from utils.log_tool import get_logger
from mapper.state_store import StateStore

logger = get_logger(name="chat_service")

_STOP_TTL = 120
_stop_flags = {}
_stop_store = StateStore("stop:", lambda: _stop_flags, lambda: _STOP_TTL)


def set_stop(session_id: str) -> None:
    """设置停止标志；StateStore 负责 Redis + 本地双写与 TTL。"""
    _stop_store.set(session_id, True)


def is_stopped(session_id: str) -> bool:
    """查询停止标志；过期即清理，不误杀下一轮。"""
    value = _stop_store.get(session_id)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= time.time():
            _stop_store.delete(session_id)
            return False
    return bool(value)


def clear_stop(session_id: str) -> None:
    _stop_store.delete(session_id)


def make_stop_probe(session_id: str, min_interval: float = 0.15) -> Callable[[], bool]:
    """节流的停止探测：流式循环每个 chunk 查一次，节流到至多 ~7 次/秒。"""
    last = [0.0]

    def probe() -> bool:
        now = time.monotonic()
        if now - last[0] >= min_interval:
            last[0] = now
            return is_stopped(session_id)
        return False

    return probe


def acquire_turn_lock(session_id: str) -> bool:
    from gateway.redis_store import acquire_lock

    return acquire_lock(f"lock:session:{session_id}")


def release_turn_lock(session_id: str) -> None:
    from gateway.redis_store import release_lock

    release_lock(f"lock:session:{session_id}")


def _rollback_user(session_id: str) -> None:
    from mapper.context_store import rollback_last_user_message

    try:
        rollback_last_user_message(session_id)
    except Exception as e:  # noqa: BLE001
        logger.warning("[ChatService] rollback user failed: %s", e)


def _finish_turn(session_id: str, query: str, answer: str) -> dict:
    """正常收尾：assistant 落盘、首轮生成标题、返回 meta。"""
    from mapper.context_store import (
        append_message, get_last_models, get_session_title, set_last_models, set_session_title,
    )
    from service.model_catalog import models_in_text
    from service.session_service import generate_session_title
    from service.sops import has_active_sop
    from mapper import trace_store

    last_models = get_last_models(session_id)
    found = models_in_text(answer)
    if found:
        set_last_models(session_id, found)
        last_models = found
    append_message(session_id, "assistant", answer, models=last_models)
    sop_active = bool(has_active_sop(session_id))
    meta = {"branch": "", "sop_active": sop_active, "anchor": None}
    try:
        if not get_session_title(session_id):
            set_session_title(session_id, generate_session_title(query, answer))
    except Exception as e:  # noqa: BLE001
        logger.warning("[ChatService] generate title failed: %s", e)
    try:
        turn = trace_store.find_turn(session_id, query) or {}
        meta = {"branch": turn.get("branch") or "",
                "sop_active": sop_active,
                "anchor": {"date": turn.get("date"),
                           "turn_index": turn.get("turn_index")}}
    except Exception as e:  # noqa: BLE001
        logger.warning("[ChatService] build meta failed: %s", e)
    return meta


def stream_turn(request: ChatRequest, ask_stream_func=None) -> Iterator[TurnEvent]:
    """跑完一轮问答并交付统一事件。

    调用方需先 acquire_turn_lock；停止 / 异常 / 断连的收尾都在这里完成。
    """
    req = request
    if ask_stream_func is None:
        from service.agent import ask_stream as ask_stream_func

    sid = req.session_id
    probe = make_stop_probe(sid)
    parts: list[str] = []
    completed = False
    stopped = False
    try:
        # 上一轮若在 user 落盘后、assistant 落盘前被进程杀掉，会留下尾部孤儿；
        # 新轮开始前清掉，避免它进入本轮历史。清理失败不影响正常回答。
        from mapper.context_store import repair_orphan_user
        repair_orphan_user(sid)
    except Exception as e:  # noqa: BLE001
        logger.warning("[ChatService] repair orphan user failed: %s", e)
    try:
        try:
            for chunk in ask_stream_func(req, stop_check=probe):
                if probe():
                    stopped = True
                    break
                parts.append(chunk)
                yield TurnEvent(kind="delta", text=chunk)
            if not stopped and is_stopped(sid):
                stopped = True
        except Exception as e:  # noqa: BLE001
            logger.error("[ChatService] turn failed: %s", e)
            _rollback_user(sid)
            yield TurnEvent(kind="error", text="生成失败，请重试")
            yield TurnEvent(kind="done")
            completed = True
            return
        if stopped:
            _rollback_user(sid)
            yield TurnEvent(kind="stopped")
            completed = True
            return
        meta = _finish_turn(sid, req.query, "".join(parts))
        yield TurnEvent(kind="meta", meta=meta)
        yield TurnEvent(kind="done")
        completed = True
    finally:
        if not completed:
            _rollback_user(sid)
        # 无论正常结束、停止、异常还是断连，都清掉本轮停止标志，避免下一轮误停。
        clear_stop(sid)
