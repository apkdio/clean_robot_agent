"""Trace v5 文件路径：单会话单文件（固定在会话首次创建的日期目录）。"""
from __future__ import annotations

import os
import re
from typing import Optional

from common.config import get_trace_config, resolve_path
from common.time_utils import today_compact

_DATE_RE = re.compile(r"^\d{8}$")
_TRACE_FILE_RE = re.compile(r"^(\d{8})/([0-9A-Za-z_.-]+)$")


def _safe_session_id(session_id: str) -> str:
    raw = session_id or "default"
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", raw).strip("._") or "default"


def root_dir() -> str:
    override = os.environ.get("AGENTLOOP_TRACE_DIR")
    if override:
        return str(resolve_path(override))
    configured = get_trace_config().get("dir") or "data/traces"
    return str(resolve_path(configured))


def _norm_day(day: str = "") -> str:
    raw = str(day or "").strip().replace("-", "")
    return raw if _DATE_RE.match(raw) else today_compact()


def day_dir(day: str = "", create: bool = False) -> str:
    path = os.path.join(root_dir(), _norm_day(day))
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def _existing_session_dir(session_id: str) -> Optional[str]:
    sid = _safe_session_id(session_id)
    root = root_dir()
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    for name in names:
        if not _DATE_RE.match(name):
            continue
        candidate = os.path.join(root, name, sid)
        if os.path.isdir(candidate):
            return candidate
    return None


def session_dir(session_id: str, day: str = "", create: bool = False) -> str:
    """会话目录：已有则始终复用首次创建的日期目录，否则落到 day/今天目录。"""
    existing = _existing_session_dir(session_id)
    if existing:
        return existing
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


def trace_file_id(session_id: str, day: str = "") -> str:
    """逻辑 trace_file 标识：<YYYYMMDD>/<session_id>（已有会话取首次创建日期）。"""
    sid = _safe_session_id(session_id)
    existing = _existing_session_dir(session_id)
    if existing:
        day8 = os.path.basename(os.path.dirname(existing))
    else:
        day8 = _norm_day(day)
    return "%s/%s" % (day8, sid)


def parse_trace_file(trace_file: str) -> Optional[tuple[str, str]]:
    """解析 <YYYYMMDD>/<session_id>；非法返回 None。"""
    match = _TRACE_FILE_RE.match(str(trace_file or "").strip())
    if not match:
        return None
    return match.group(1), match.group(2)


def path_from_trace_file(trace_file: str, kind: str = "") -> str:
    parsed = parse_trace_file(trace_file)
    if not parsed:
        return ""
    day8, sid = parsed
    name = sid + (f".{kind}.jsonl" if kind else ".jsonl")
    return os.path.join(root_dir(), day8, sid, name)
