"""Trace 旁路：执行事件、多步 chunks、feedback。"""
from __future__ import annotations

import json
import os
import threading

from common.logging import get_logger
from common.time_utils import now_iso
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
    if not path:
        return False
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


_ENVELOPE_KEYS = ("v", "ts", "session_id", "trace_index",
                  "context_turn_index", "trace_file", "event")


def event(event_name: str, *, turn: dict | None = None, **facts) -> None:
    if not turn:
        return
    try:
        sid = turn.get("session_id")
        path = paths.path(sid, EVENT_KIND, day=turn.get("_day") or "", create=True)
        rec = {
            "v": SIDE_VERSION,
            "ts": now_iso(),
            "session_id": sid,
            "trace_index": turn.get("trace_index"),
            "context_turn_index": turn.get("context_turn_index"),
            "trace_file": turn.get("trace_file") or "",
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


def _sidecar_path(session_id: str, kind: str, day: str = "",
                  trace_file: str = "", *, create: bool = False) -> str:
    if trace_file:
        parsed = paths.path_from_trace_file(trace_file, kind)
        if parsed:
            if create:
                os.makedirs(os.path.dirname(parsed), exist_ok=True)
            return parsed
    if not session_id:
        return ""
    return paths.path(session_id, kind, day=day, create=create)


def events_of(session_id: str, day: str = "", *, trace_file: str = "") -> list[dict]:
    path = _sidecar_path(session_id, EVENT_KIND, day=day, trace_file=trace_file)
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


def prune_turn_events(session_id: str, day: str, turn_index=None, *,
                      trace_index=None, trace_file: str = "") -> int:
    path = _sidecar_path(session_id, EVENT_KIND, day=day, trace_file=trace_file)
    if not path or not os.path.isfile(path):
        return 0
    target = trace_index if trace_index is not None else turn_index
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
                idx = rec.get("trace_index", rec.get("turn_index"))
                if str(idx) == str(target):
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
                step: int | None = None, *, trace_file: str = "",
                trace_index: int | None = None) -> list[dict]:
    path = _sidecar_path(session_id, CHUNK_KIND, day=day, trace_file=trace_file)
    target = trace_index if trace_index is not None else turn_index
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
                idx = rec.get("trace_index", rec.get("turn_index"))
                if target is not None and idx != target:
                    continue
                if step is not None and rec.get("step") != step:
                    continue
                out.append(rec)
    except OSError:
        pass
    return out


def append_chunk_record(record: dict) -> str:
    path = _sidecar_path(record.get("session_id"), CHUNK_KIND,
                         day=record.get("_day") or "",
                         trace_file=record.get("trace_file") or "", create=True)
    payload = {k: v for k, v in record.items() if k != "_day"}
    append_jsonl(path, payload)
    return path


def feedback_turn(ctx: dict, rating: str, reason: str = "", note: str = "") -> bool:
    ctx = ctx or {}
    sid = ctx.get("session_id")
    trace_file = ctx.get("trace_file") or ""
    if not sid or not (trace_file or ctx.get("date")):
        return False
    trace_index = ctx.get("trace_index", ctx.get("turn_index"))
    rec = {
        "v": SIDE_VERSION,
        "ts": now_iso(),
        "session_id": sid,
        "trace_file": trace_file,
        "trace_index": trace_index,
        "context_turn_index": ctx.get("context_turn_index"),
        "query": ctx.get("query"),
        "tag": ctx.get("tag"),
        "rating": rating,
        "reason": reason or "",
        "note": note or "",
    }
    path = _sidecar_path(sid, FEEDBACK_KIND, day=ctx.get("date") or "",
                         trace_file=trace_file, create=True)
    return append_jsonl(path, rec)


def feedback_of(session_id: str, date: str = "", turn_index=None, *,
                trace_file: str = "", trace_index=None) -> dict:
    tf = trace_file or (date if "/" in str(date or "") else "")
    day = "" if tf else date
    path = _sidecar_path(session_id, FEEDBACK_KIND, day=day, trace_file=tf)
    target = trace_index if trace_index is not None else turn_index
    found = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                idx = rec.get("trace_index", rec.get("turn_index"))
                if idx == target:
                    found = rec
    except OSError:
        pass
    return found


def feedbacks_of(session_id: str, *, trace_file: str = "") -> list[dict]:
    """读取会话全部反馈记录（按文件顺序，调用方可按 trace_file+trace_index 取最后一条）。"""
    path = _sidecar_path(session_id, FEEDBACK_KIND, trace_file=trace_file)
    out: list[dict] = []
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
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out
