"""会话消息落盘：按创建日期分目录的 jsonl，一轮以 assistant 结尾。"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

from common.config import resolve_path

ROLES = ("user", "assistant", "tool")
_TS_FORMAT = "%Y%m%d_%H%M"
_TS_SUFFIX_RE = re.compile(r"_(\d{8}_\d{4})$")
_lock = threading.RLock()


def _root() -> str:
    override = os.environ.get("AGENTLOOP_CONTEXT_DIR")
    if override:
        return str(Path(override))
    return str(resolve_path("data/context"))


def _safe_session_id(session_id: str) -> str:
    raw = str(session_id or "default")
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", raw).strip("._") or "default"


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


def _file_for(session_id: str, *, create: bool = False) -> str | None:
    found = _find_file(session_id)
    if found is not None:
        return found
    return _new_file(session_id) if create else None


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
        if not path or not os.path.isfile(path):
            return False
        try:
            os.remove(path)
        except OSError:
            return False
        parent = os.path.dirname(path)
        root = os.path.abspath(_root())
        if os.path.abspath(parent) != root and os.path.abspath(parent).startswith(root):
            try:
                os.rmdir(parent)
            except OSError:
                pass
        return True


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
