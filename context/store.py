"""会话消息落盘：按创建日期分目录的 jsonl，一轮以 assistant 结尾。

每条消息字段：
  role: user / assistant / tool / summary
  content / ts（+08:00 ISO）
  turn_index（context 轮次，重答覆盖复用）/ msg_index（轮内序号）
  trace_file（<YYYYMMDD>/<session_id>）/ trace_index（本 context 轮关联的 trace_index 列表）
  retry: true（重答轮消息）
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path

from common.config import resolve_path
from common.time_utils import now, now_iso

ROLES = ("user", "assistant", "tool", "summary")
_TS_FORMAT = "%Y%m%d_%H%M"
_TS_SUFFIX_RE = re.compile(r"_(\d{8}_\d{4})$")
_lock = threading.RLock()
_path_cache: dict[tuple[str, str], tuple[str, str]] = {}
_PATH_CACHE_MAX = 512


def _root() -> str:
    override = os.environ.get("AGENTLOOP_CONTEXT_DIR")
    if override:
        return str(Path(override))
    return str(resolve_path("data/context"))


_SESSION_ID_RE = re.compile(r"^[0-9A-Za-z_.-]+$")


def _safe_session_id(session_id: str) -> str:
    raw = str(session_id or "default")
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", raw).strip("._") or "default"


def is_valid_session_id(session_id: str) -> bool:
    if not isinstance(session_id, str) or not _SESSION_ID_RE.fullmatch(session_id):
        return False
    return session_id not in (".", "..") and len(session_id) <= 128


def ensure_session_id(session_id) -> str:
    if is_valid_session_id(session_id):
        return session_id
    return str(uuid.uuid4())


normalize_session_id = ensure_session_id


def list_sessions() -> list[dict]:
    """列出所有会话：session_id / title / messages / created_at / updated_at。"""
    root = _root()
    if not os.path.isdir(root):
        return []
    sessions = []
    for day in sorted(os.listdir(root), reverse=True):
        day_path = os.path.join(root, day)
        if not os.path.isdir(day_path):
            continue
        for name in sorted(os.listdir(day_path)):
            if not name.endswith(".jsonl"):
                continue
            full = os.path.join(day_path, name)
            stem = name[:-6]
            match = _TS_SUFFIX_RE.search(stem)
            sid = _strip_created(stem)
            created = ""
            if match:
                try:
                    from datetime import datetime
                    created = datetime.strptime(
                        match.group(1), _TS_FORMAT).isoformat(timespec="minutes")
                except ValueError:
                    created = ""
            rows = [msg for _raw, msg in _read_rows(full)]
            if not rows:
                continue
            title = ""
            meta_path = os.path.join(day_path, stem + ".meta.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, encoding="utf-8") as f:
                        meta = json.load(f)
                    if isinstance(meta, dict):
                        title = str(meta.get("title") or "")
                except Exception:  # noqa: BLE001
                    title = ""
            if not title:
                for msg in rows:
                    if msg.get("role") == "user":
                        title = str(msg.get("content") or "")[:20]
                        break
            updated = str(rows[-1].get("ts") or "")
            sessions.append({
                "session_id": sid,
                "title": title or "（空会话）",
                "summary": title or "（空会话）",
                "messages": len(rows),
                "created_at": created,
                "ts": updated,
                "updated_at": updated,
            })
    sessions.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return sessions


def _strip_created(stem: str) -> str:
    return _TS_SUFFIX_RE.sub("", stem)


def _find_file(session_id: str) -> str | None:
    root = _root()
    if not os.path.isdir(root):
        return None
    target = _safe_session_id(session_id)
    for day in sorted(os.listdir(root)):
        day_path = os.path.join(root, day)
        if not os.path.isdir(day_path):
            continue
        for name in sorted(os.listdir(day_path)):
            if name.endswith(".jsonl") and _strip_created(name[:-6]) == target:
                return os.path.join(day_path, name)
    return None


def _new_file(session_id: str) -> str:
    clock = now()
    day = clock.strftime("%Y%m%d")
    created = clock.strftime(_TS_FORMAT)
    return os.path.join(_root(), day, "%s_%s.jsonl" % (_safe_session_id(session_id), created))


def _meta_from_file(path: str) -> str:
    return (path[:-6] if path.endswith(".jsonl") else path) + ".meta.json"


def _paths_for(session_id: str, *, create: bool = False) -> tuple[str | None, str | None]:
    root = os.path.abspath(_root())
    key = (root, str(session_id))
    with _lock:
        cached = _path_cache.get(key)
        if cached is not None:
            if os.path.isfile(cached[0]):
                return cached
            _path_cache.pop(key, None)
        found = _find_file(session_id)
        if found is not None:
            pair = (found, _meta_from_file(found))
        elif create:
            created = _new_file(session_id)
            pair = (created, _meta_from_file(created))
        else:
            return None, None
        if len(_path_cache) >= _PATH_CACHE_MAX:
            _path_cache.pop(next(iter(_path_cache)), None)
        _path_cache[key] = pair
        return pair


def _file_for(session_id: str, *, create: bool = False) -> str | None:
    return _paths_for(session_id, create=create)[0]


def _meta_path_for(session_id: str, *, create: bool = False) -> str | None:
    return _paths_for(session_id, create=create)[1]


def _load_meta(session_id: str) -> dict:
    path = _meta_path_for(session_id)
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def get_meta(session_id: str) -> dict:
    return dict(_load_meta(session_id))


def update_meta(session_id: str, **fields) -> dict:
    with _lock:
        path = _meta_path_for(session_id, create=True)
        if not path:
            return {}
        data = _load_meta(session_id)
        data.update(fields)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, default=str)
            os.replace(tmp, path)
        except OSError:
            try:
                if os.path.exists(path + ".tmp"):
                    os.remove(path + ".tmp")
            except OSError:
                pass
        return data


def get_session_title(session_id: str) -> str | None:
    return _load_meta(session_id).get("title")


def set_session_title(session_id: str, title: str) -> dict:
    return update_meta(session_id, title=str(title or ""))


def _read_rows(path: str) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []
    if not path or not os.path.isfile(path):
        return rows
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    rows.append((line, msg))
    except OSError:
        return []
    return rows


def _read_messages(path: str | None) -> list[dict]:
    return [msg for _raw, msg in _read_rows(path or "")]


def _write_messages(path: str, rows: list[dict]) -> bool:
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            for msg in rows:
                f.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        return False


def _turn_index(msg: dict) -> int | None:
    value = msg.get("turn_index")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


turn_index_of = _turn_index


def _msg_index(msg: dict) -> int | None:
    value = msg.get("msg_index")
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _group_rows(rows: list[dict]) -> list[dict]:
    """按 context turn_index 分组；旧数据无该字段时按 user 边界兜底分组。"""
    has_turn = any(_turn_index(msg) is not None for msg in rows)
    groups: list[dict] = []
    if has_turn:
        by_index: dict[int, dict] = {}
        for pos, msg in enumerate(rows):
            idx = _turn_index(msg)
            if idx is None:
                idx = groups[-1]["turn_index"] if groups else 0
            group = by_index.get(idx)
            if group is None:
                group = {"turn_index": idx, "indices": []}
                by_index[idx] = group
                groups.append(group)
            group["indices"].append(pos)
        return groups
    current = None
    for pos, msg in enumerate(rows):
        if msg.get("role") == "user" or current is None:
            current = {"turn_index": len(groups) + 1, "indices": []}
            groups.append(current)
        current["indices"].append(pos)
    return groups


def _valid_turn_roles(roles: list[str]) -> bool:
    """完整 turn 序列：user (assistant tool+)* assistant（允许一轮多次工具调用）。"""
    if len(roles) < 2 or roles[0] != "user" or roles[-1] != "assistant":
        return False
    i = 1
    while i < len(roles) - 1:
        if roles[i] != "assistant":
            return False
        i += 1
        if i >= len(roles) or roles[i] != "tool":
            return False
        while i < len(roles) and roles[i] == "tool":
            i += 1
    return roles[-1] == "assistant"


def _normalize_trace_index(value) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    items = [value] if isinstance(value, int) else list(value) if isinstance(value, (list, tuple)) else []
    out = sorted({int(v) for v in items if isinstance(v, int) and not isinstance(v, bool)})
    return out


def last_turn_index(session_id: str) -> int:
    """当前会话已落盘的最大 context turn_index；无则 0。"""
    rows = _read_messages(_file_for(session_id))
    return max((_turn_index(msg) for msg in rows if _turn_index(msg) is not None), default=0)


def next_turn_index(session_id: str) -> int:
    return last_turn_index(session_id) + 1


def last_turn_user_text(session_id: str) -> str:
    """最后一条带 user 的 context 消息内容（供重答同 query 判定）。"""
    rows = _read_messages(_file_for(session_id))
    for msg in reversed(rows):
        if msg.get("role") == "user":
            return str(msg.get("content") or "")
    return ""


def append_message(session_id: str, role: str, content: str, *,
                   turn_index: int | None = None,
                   msg_index: int | None = None,
                   trace_file: str | None = None,
                   trace_index=None,
                   retry: bool | None = None,
                   **meta) -> None:
    role = str(role or "").strip().lower()
    if role not in ROLES:
        raise ValueError("role 不在闭集内：%r" % role)
    text = "" if content is None else str(content)
    trace_indices = _normalize_trace_index(trace_index)
    with _lock:
        path = _file_for(session_id, create=True)
        rows = _read_messages(path)
        if turn_index is None:
            last = max((_turn_index(m) or 0 for m in rows), default=0)
            if role == "user" or last <= 0:
                turn_index = last + 1
            elif role == "summary":
                turn_index = last
            else:
                last_ti = _turn_index(rows[-1]) if rows else None
                turn_index = last_ti if last_ti is not None else last
                if turn_index <= 0:
                    turn_index = 1
        if msg_index is None:
            same = [m for m in rows if _turn_index(m) == turn_index]
            msg_index = max((_msg_index(m) or 0 for m in same), default=0) + 1
        msg = dict(meta)
        msg.update({
            "role": role,
            "content": text,
            "ts": now_iso(),
            "turn_index": int(turn_index),
            "msg_index": int(msg_index),
        })
        if trace_file:
            msg["trace_file"] = str(trace_file)
        if trace_indices is not None:
            msg["trace_index"] = trace_indices
        if retry:
            msg["retry"] = True
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")


def get_recent(session_id: str, n: int | None = None) -> list[dict]:
    path = _file_for(session_id)
    if not path:
        return []
    rows = _read_messages(path)
    if n is not None and n > 0:
        rows = rows[-n:]
    return rows


def delete_session(session_id: str) -> bool:
    with _lock:
        path = _file_for(session_id)
        meta_path = _meta_path_for(session_id)
        had_file = bool(path and os.path.isfile(path))
        had_meta = bool(meta_path and os.path.isfile(meta_path))
        if not had_file and not had_meta:
            return False
        if had_file:
            try:
                os.remove(path)
            except OSError:
                return False
        if had_meta:
            try:
                os.remove(meta_path)
            except OSError:
                pass
        _path_cache.pop((os.path.abspath(_root()), str(session_id)), None)
        for candidate in (path, meta_path):
            if not candidate:
                continue
            parent = os.path.dirname(candidate)
            root = os.path.abspath(_root())
            if os.path.abspath(parent) != root and os.path.abspath(parent).startswith(root):
                try:
                    os.rmdir(parent)
                except OSError:
                    pass
        return had_file


def rollback_turn(session_id: str, turn_index: int | None = None) -> dict:
    """删除指定（默认最后一个）context 轮次及覆盖到该轮的 summary。

    返回 {"turn_index", "removed", "trace_indices"}；无变化返回 {}。
    用于重答覆盖、停止/异常回滚。
    """
    with _lock:
        path = _file_for(session_id)
        if not path or not os.path.isfile(path):
            return {}
        rows = _read_messages(path)
        if not rows:
            return {}
        groups = _group_rows(rows)
        if not groups:
            return {}
        if turn_index is None:
            target_group = groups[-1]
        else:
            target_group = next(
                (g for g in groups if g.get("turn_index") == int(turn_index)), None)
        if target_group is None:
            return {}
        target = int(target_group["turn_index"])
        remove = set(target_group["indices"])
        has_field_turns = any(_turn_index(m) is not None for m in rows)
        if has_field_turns:
            for i, msg in enumerate(rows):
                ti = _turn_index(msg)
                if msg.get("role") == "summary" and ti is not None and ti >= target:
                    remove.add(i)
        removed_msgs = [rows[i] for i in sorted(remove)]
        kept = [msg for i, msg in enumerate(rows) if i not in remove]
        trace_indices = sorted({
            int(v) for msg in removed_msgs
            for v in (msg.get("trace_index") or [])
            if isinstance(v, int) and not isinstance(v, bool)
        })
        if not kept:
            delete_session(session_id)
        elif not _write_messages(path, kept):
            return {}
        return {"turn_index": target, "removed": len(removed_msgs),
                "trace_indices": trace_indices}


def rollback_last_user_message(session_id: str) -> int:
    """兼容入口：回滚最后一个 context 轮次，返回删除条数。"""
    result = rollback_turn(session_id)
    return int(result.get("removed") or 0)


def cleanup_interrupted_turn(session_id: str) -> int:
    """清理尾部未完成的 turn（不在合法 role 枚举内则整轮删除）。

    合法序列：user, assistant | user, (assistant, tool+)*, assistant；
    末尾允许附加 summary（不参与枚举校验）。summary 本身不会被误删。
    """
    with _lock:
        path = _file_for(session_id)
        if not path:
            return 0
        rows = _read_messages(path)
        if not rows:
            return 0
        removed = 0
        while rows:
            groups = _group_rows(rows)
            if not groups:
                break
            last = groups[-1]
            group_msgs = [rows[i] for i in last["indices"]]
            roles = [str(msg.get("role") or "") for msg in group_msgs]
            core = list(roles)
            while core and core[-1] == "summary":
                core.pop()
            if _valid_turn_roles(core):
                break
            remove = set(last["indices"])
            rows = [msg for i, msg in enumerate(rows) if i not in remove]
            removed += len(remove)
        if removed:
            if not rows:
                delete_session(session_id)
            else:
                _write_messages(path, rows)
        return removed
