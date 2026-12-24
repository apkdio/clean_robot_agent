"""会话消息落盘：按创建日期分目录的 jsonl，一轮以 assistant 结尾。"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from common.config import resolve_path

ROLES = ("user", "assistant", "tool")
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
    now = datetime.now()
    day = now.strftime("%Y%m%d")
    created = now.strftime(_TS_FORMAT)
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


def get_last_models(session_id: str) -> list:
    value = _load_meta(session_id).get("last_models")
    return list(value) if isinstance(value, list) else []


def set_last_models(session_id: str, models) -> dict:
    return update_meta(session_id, last_models=list(models or []))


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


def append_message(session_id: str, role: str, content: str, **meta) -> None:
    role = str(role or "").strip().lower()
    if role not in ROLES:
        raise ValueError("role 不在闭集内：%r" % role)
    text = "" if content is None else str(content)
    msg = {"role": role, "content": text,
           "ts": datetime.now().isoformat(timespec="seconds")}
    msg.update(meta)
    with _lock:
        path = _file_for(session_id, create=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg, ensure_ascii=False, default=str) + "\n")


def get_recent(session_id: str, n: int | None = None) -> list[dict]:
    path = _file_for(session_id)
    if not path:
        return []
    rows = [msg for _raw, msg in _read_rows(path)]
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


def rollback_last_user_message(session_id: str) -> int:
    """删除最后一条 user 及其后的消息；用于 retry / 停止回滚。"""
    with _lock:
        path = _file_for(session_id)
        if not path or not os.path.isfile(path):
            return 0
        parsed = _read_rows(path)
        cutoff = None
        for index in range(len(parsed) - 1, -1, -1):
            if parsed[index][1].get("role") == "user":
                cutoff = index
                break
        if cutoff is None:
            return 0
        kept = parsed[:cutoff]
        removed = len(parsed) - len(kept)
        if not kept:
            delete_session(session_id)
            return removed
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for raw, _msg in kept:
                    f.write(raw + "\n")
            os.replace(tmp, path)
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return 0
        return removed


def cleanup_interrupted_turn(session_id: str) -> int:
    """回滚末尾未以 assistant 结尾的轮次；回滚后会话为空则删除整个会话文件。"""
    with _lock:
        path = _file_for(session_id)
        if not path:
            return 0
        parsed = _read_rows(path)
        if not parsed or parsed[-1][1].get("role") == "assistant":
            return 0
        cut = len(parsed)
        while cut > 0 and parsed[cut - 1][1].get("role") != "assistant":
            cut -= 1
        removed = len(parsed) - cut
        if cut == 0:
            delete_session(session_id)
            return removed
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                for raw, _msg in parsed[:cut]:
                    f.write(raw + "\n")
            os.replace(tmp, path)
        except OSError:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            return 0
        return removed
