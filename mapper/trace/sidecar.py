"""trace 旁路证据：事件、召回片段与用户评价。

旁路文件与主 trace 同目录；写入 best-effort，读不到返回空。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime

from mapper.trace import facts as fact_utils
from mapper.trace import paths
from utils.log_tool import get_logger

logger = get_logger(name="trace_sidecar")

SIDE_VERSION = 1
# 旁路证据（chunks / feedback）共用的 schema 版本，字段名同为 v
CHUNK_KIND = "chunks"
FEEDBACK_KIND = "feedback"
EVENT_KIND = "events"
CHUNK_MAX_CHARS = 4000       # 单片正文上限（防极端长条目把旁路文件撑爆）
FEEDBACK_LOOKBACK_DAYS = 7   # 标注时按 query 往回找轮次的天数


def _append(path: str, record: dict, durable: bool = False) -> bool:
    """追写一行 JSON（best-effort）；durable=True 时 flush 并 fsync。"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if durable:
                f.flush()
                os.fsync(f.fileno())
        return True
    except Exception:  # noqa: BLE001
        return False


_event_locks = {}
_event_locks_guard = threading.Lock()


def _event_lock(path: str) -> threading.Lock:
    with _event_locks_guard:
        return _event_locks.setdefault(path, threading.Lock())


def _event(event: str, *, turn=None, **facts) -> None:
    """旁路事件日志：执行中逐条追加，进程崩溃后仍可复原到崩溃前一步。"""
    from mapper.trace import write

    if turn is None:
        turn = getattr(write._local, "turn", None) or getattr(write._local, "event_turn", None)
    if not turn:
        return
    try:
        sid = turn.get("session_id")
        path = paths._path(sid, EVENT_KIND, create=True,
                           day=turn.get("_day") or "")
        if not path:
            return
        rec = {
            "v": SIDE_VERSION,
            "ts": datetime.now().isoformat(timespec="seconds"),
            "session_id": sid,
            "turn_index": turn.get("turn_index"),
            "event": event,
        }
        for key, value in (facts or {}).items():
            if isinstance(value, dict):
                rec.update(fact_utils.to_facts(value))
            else:
                rec[key] = fact_utils.to_fact(value)
        with _event_lock(path):
            _append(path, rec)
    except Exception:  # noqa: BLE001
        pass


def prune_turn_events(session_id: str, day: str, turn_index) -> int:
    """删除指定轮次的 event 行；保留其他轮和坏行，失败只告警。

    返回删除行数；-1 表示锁被占用或清理失败，调用方应保留 event 作为降级。
    """
    path = paths._path(session_id, EVENT_KIND, day=day)
    if not path or not os.path.isfile(path):
        return 0
    lock = _event_lock(path)
    if not lock.acquire(blocking=False):
        logger.warning("[Trace] event prune skipped (locked): %s turn=%s", path, turn_index)
        return -1
    try:
        kept, removed, malformed = [], 0, 0
        with open(path, encoding="utf-8") as f:
            for raw in f:
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    kept.append(raw if raw.endswith("\n") else raw + "\n")
                    malformed += 1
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
        if malformed:
            logger.warning("[Trace] event prune kept %d malformed line(s): %s",
                           malformed, path)
        return removed
    except Exception as e:  # noqa: BLE001
        logger.warning("[Trace] event prune failed: %s (%s)", path, e)
        return -1
    finally:
        lock.release()


def event(event: str, **facts) -> None:
    """公开事件入口：业务代码也可向旁路日志追加事件。"""
    _event(event, **facts)


def events_of(session_id: str, day: str = "") -> list:
    """读某会话某天的事件日志；文件不存在返回空列表。"""
    path = paths._path(session_id, EVENT_KIND, day=day)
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


def feedback_turn(ctx: dict, rating: str, reason: str = "", note: str = "") -> None:
    """把「有用/无用」标注落到该轮所在日期目录的 feedback 旁路。"""
    sid = (ctx or {}).get("session_id")
    if not sid or not (ctx or {}).get("date"):
        return
    rec = {"v": SIDE_VERSION, "ts": datetime.now().isoformat(timespec="seconds"),
           "session_id": sid, "turn_index": (ctx or {}).get("turn_index"),
           "query": (ctx or {}).get("query"), "tag": (ctx or {}).get("tag"),
           "rating": rating, "reason": reason or "", "note": note or ""}
    _append(paths._path(sid, FEEDBACK_KIND, day=ctx.get("date"), create=True), rec)


def feedback_of(session_id: str, date: str, turn_index: int) -> dict:
    """该轮已有的标注（同一轮只认一条）；没有返回空。"""
    path = paths._path(session_id, FEEDBACK_KIND, day=date)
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
                if rec.get("turn_index") == turn_index:
                    return rec
    except OSError:
        pass
    return {}


def effective_feedbacks(session_id: str, date: str = "") -> dict:
    """该会话（某天）每轮的生效标注：同一轮有多条时取最后一条。"""
    out = {}
    want = date.replace("-", "")
    for day, path in paths.day_files(session_id, FEEDBACK_KIND):
        if want and day != want:
            continue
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
                    out[rec.get("turn_index")] = rec
        except OSError:
            continue
    return out


def _iso_day(day: str) -> str:
    raw = str(day or "").replace("-", "")
    if len(raw) == 8 and raw.isdigit():
        return "%s-%s-%s" % (raw[:4], raw[4:6], raw[6:])
    return str(day or "")


def effective_feedbacks_by_anchor(session_id: str) -> dict:
    """该会话按 (YYYY-MM-DD, turn_index) 取生效反馈；同一轮多条以最后一条为准。"""
    out = {}
    for day, path in paths.day_files(session_id, FEEDBACK_KIND):
        date = _iso_day(day)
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
                    if not isinstance(rec, dict):
                        continue
                    turn_index = rec.get("turn_index")
                    if turn_index is None:
                        continue
                    out[(date, turn_index)] = rec
        except OSError:
            continue
    return out
