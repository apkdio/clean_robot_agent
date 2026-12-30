"""Trace v5 读取侧：按单会话 trace 文件 / trace_file 标识读取。"""
from __future__ import annotations

import json
import os

from trace import paths, sidecar
from trace.schema import TRACE_VERSION


def _read_path_rows(path: str) -> list[dict]:
    rows = []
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
                if rec.get("v") == TRACE_VERSION:
                    rows.append(rec)
    except OSError:
        pass
    return rows


def _resolve_input_path(session_id: str, date: str = "", trace_file: str = "") -> str:
    tf = trace_file or (date if "/" in str(date or "") else "")
    if tf:
        return paths.path_from_trace_file(tf)
    return paths.path(session_id, day=date)


def _read_rows(session_id: str, day: str = "", *, trace_file: str = "") -> list[dict]:
    return _read_path_rows(_resolve_input_path(session_id, day, trace_file))


def read_turns(session_id: str, day: str = "", *, trace_file: str = "") -> list[dict]:
    return _read_rows(session_id, day=day, trace_file=trace_file)


def _trace_file_for_path(path: str) -> str:
    try:
        rel = os.path.relpath(os.path.dirname(path), paths.root_dir())
    except ValueError:
        return ""
    return rel.replace("\\", "/")


def latest_turn(session_id: str) -> dict:
    if not session_id:
        return {}
    candidates = []
    sid = paths._safe_session_id(session_id)
    for directory in paths.session_dirs():
        if os.path.basename(directory) != sid:
            continue
        path = os.path.join(directory, sid + ".jsonl")
        rows = _read_path_rows(path)
        if rows:
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0.0
            candidates.append((mtime, path, rows[-1]))
    if not candidates:
        return {}
    _mtime, path, rec = max(candidates, key=lambda item: item[0])
    trace_index = rec.get("trace_index", rec.get("turn_index"))
    return {
        "session_id": session_id,
        "date": paths.date_of_path(path),
        "trace_file": _trace_file_for_path(path),
        "trace_index": trace_index,
        "turn_index": trace_index,
        "query": rec.get("query"),
        "tag": rec.get("tag"),
        "branch": rec.get("branch"),
        "aborted": bool(rec.get("aborted")),
    }


def find_turn_by_index(session_id: str, date: str = "", turn_index=None, *,
                       trace_file: str = "", trace_index=None) -> dict:
    index = trace_index if trace_index is not None else turn_index
    for rec in _read_rows(session_id, day=date, trace_file=trace_file):
        idx = rec.get("trace_index", rec.get("turn_index"))
        if idx == index:
            return rec
    return {}


def find_turn_by_trace_file(trace_file: str, trace_index: int) -> dict:
    for rec in _read_path_rows(paths.path_from_trace_file(trace_file)):
        idx = rec.get("trace_index", rec.get("turn_index"))
        if idx == trace_index:
            return rec
    return {}


def read_turn(session_id: str, date: str = "", turn_index=None, *,
              trace_file: str = "", trace_index=None) -> dict:
    return find_turn_by_index(
        session_id, date, turn_index, trace_file=trace_file, trace_index=trace_index)


def find_turn(session_id: str, query: str, days: int = 7) -> dict:
    trace_file = paths.trace_file_id(session_id)
    path = paths.path(session_id)
    for rec in reversed(_read_path_rows(path)):
        if rec.get("query") == query and not rec.get("aborted"):
            trace_index = rec.get("trace_index", rec.get("turn_index"))
            return {
                "session_id": session_id,
                "date": paths.date_of_path(path),
                "trace_file": trace_file,
                "trace_index": trace_index,
                "turn_index": trace_index,
                "context_turn_index": rec.get("context_turn_index"),
                "query": rec.get("query"),
                "tag": rec.get("tag"),
                "branch": rec.get("branch"),
            }
    return {}


def read_chunks(session_id: str, date: str = "", turn_index: int | None = None,
                step: int | None = None, *, trace_file: str = "",
                trace_index: int | None = None) -> list[dict]:
    tf = trace_file or (date if "/" in str(date or "") else "")
    day = "" if tf else date
    return sidecar.read_chunks(
        session_id, day=day, turn_index=turn_index, step=step,
        trace_file=tf, trace_index=trace_index)
