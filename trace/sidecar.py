"""Trace 旁路：执行事件、多步 chunks、feedback。"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime

from common.logging import get_logger
from trace import paths

logger = get_logger("trace.sidecar")

SIDE_VERSION = 1
EVENT_KIND = "events"
CHUNK_KIND = "chunks"
FEEDBACK_KIND = "feedback"
CHUNK_MAX_CHARS = 4000

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(path: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(path, threading.Lock())


def append_jsonl(path: str, record: dict, durable: bool = False) -> bool:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _lock_for(path):
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                if durable:
                    f.flush()
                    os.fsync(f.fileno())
        return True
    except Exception:  # noqa: BLE001
        return False


_ENVELOPE_KEYS = ("v", "ts", "session_id", "turn_index", "event")


def event(event_name: str, **facts) -> None:
    from trace import store

    turn = getattr(store._local, "turn", None) or getattr(store._local, "event_turn", None)
    if not turn:
        return
    try:
        sid = turn.get("session_id")
        path = paths.path(sid, EVENT_KIND, day=turn.get("_day") or "", create=True)
        rec = {
            "v": SIDE_VERSION,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session_id": sid,
            "turn_index": turn.get("turn_index"),
            "event": event_name,
        }
        for key, value in (facts or {}).items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if sub_key not in _ENVELOPE_KEYS:
                        rec[sub_key] = sub_value
            elif key not in _ENVELOPE_KEYS:
                rec[key] = value
        append_jsonl(path, rec)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Trace] sidecar event failed: %s", type(exc).__name__)


def events_of(session_id: str, day: str = "") -> list[dict]:
    path = paths.path(session_id, EVENT_KIND, day=day)
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return out


def prune_turn_events(session_id: str, day: str, turn_index) -> int:
    path = paths.path(session_id, EVENT_KIND, day=day)
    if not path or not os.path.isfile(path):
        return 0
    lock = _lock_for(path)
    if not lock.acquire(blocking=False):
        return -1
    try:
        kept, removed = [], 0
        with open(path, encoding="utf-8") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    kept.append(raw if raw.endswith("\n") else raw + "\n")
                    continue
                if str(rec.get("turn_index")) == str(turn_index):
                    removed += 1
                else:
                    kept.append(raw if raw.endswith("\n") else raw + "\n")
        if not removed:
            return 0
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(kept)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        return removed
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Trace] prune events failed: %s", type(exc).__name__)
        return -1
    finally:
        lock.release()


def read_chunks(session_id: str, day: str = "", turn_index: int | None = None,
                step: int | None = None) -> list[dict]:
    path = paths.path(session_id, CHUNK_KIND, day=day)
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if turn_index is not None and rec.get("turn_index") != turn_index:
                    continue
                if step is not None and rec.get("step") != step:
                    continue
                out.append(rec)
    except OSError:
        pass
    return out


def append_chunk_record(record: dict) -> str:
    path = paths.path(record.get("session_id"), CHUNK_KIND,
                      day=record.get("_day") or "", create=True)
    payload = {k: v for k, v in record.items() if k != "_day"}
    append_jsonl(path, payload)
    return path


def feedback_turn(ctx: dict, rating: str, reason: str = "", note: str = "") -> bool:
    sid = (ctx or {}).get("session_id")
    if not sid or not (ctx or {}).get("date"):
        return False
    rec = {
        "v": SIDE_VERSION,
        "ts": datetime.now().isoformat(timespec="seconds"),
        "session_id": sid,
        "turn_index": ctx.get("turn_index"),
        "query": ctx.get("query"),
        "tag": ctx.get("tag"),
        "rating": rating,
        "reason": reason or "",
        "note": note or "",
    }
    return append_jsonl(
        paths.path(sid, FEEDBACK_KIND, day=ctx.get("date"), create=True), rec)


def feedback_of(session_id: str, date: str, turn_index: int) -> dict:
    path = paths.path(session_id, FEEDBACK_KIND, day=date)
    found = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("turn_index") == turn_index:
                    found = rec
    except OSError:
        pass
    return found
