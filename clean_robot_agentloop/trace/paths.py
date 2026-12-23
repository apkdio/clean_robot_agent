"""Trace v5 文件路径：日期目录 + 会话目录。"""
from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path

from common.config import get_trace_config, resolve_path

_DATE_RE = re.compile(r"^\d{8}$")


def _today() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _safe_session_id(session_id: str) -> str:
    raw = session_id or "default"
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", raw).strip("._") or "default"


def root_dir() -> str:
    override = os.environ.get("AGENTLOOP_TRACE_DIR")
    if override:
        return str(Path(override))
    configured = get_trace_config().get("dir") or "data/traces"
    return str(resolve_path(configured))


def day_dir(day: str = "", create: bool = False) -> str:
    day = (day or _today()).replace("-", "")
    path = os.path.join(root_dir(), day)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def session_dir(session_id: str, day: str = "", create: bool = False) -> str:
    path = os.path.join(day_dir(day, create=create), _safe_session_id(session_id))
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def path(session_id: str, kind: str = "", day: str = "", create: bool = False) -> str:
    base = session_dir(session_id, day=day, create=create)
    name = _safe_session_id(session_id) + (f".{kind}.jsonl" if kind else ".jsonl")
    return os.path.join(base, name)


def session_dirs() -> list[str]:
    root = root_dir()
    out = []
    try:
        for name in sorted(os.listdir(root)):
            day_path = os.path.join(root, name)
            if not _DATE_RE.match(name) or not os.path.isdir(day_path):
                continue
            for sid in sorted(os.listdir(day_path)):
                full = os.path.join(day_path, sid)
                if os.path.isdir(full):
                    out.append(full)
    except OSError:
        pass
    return out


def date_of_path(file_path: str) -> str:
    day = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
    if _DATE_RE.match(day):
        return "%s-%s-%s" % (day[:4], day[4:6], day[6:])
    return ""
