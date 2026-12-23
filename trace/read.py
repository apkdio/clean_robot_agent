"""Trace v5 读取侧：只读取 v5 主 trace，旧版本文件保留但不误读。"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

from trace import paths, sidecar
from trace.schema import TRACE_VERSION


def _read_rows(session_id: str, day: str = "") -> list[dict]:
    path = paths.path(session_id, day=day)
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


def read_turns(session_id: str, day: str = "") -> list[dict]:
    return _read_rows(session_id, day=day)


def latest_turn(session_id: str) -> dict:
    if not session_id:
        return {}
    candidates = []
    for directory in paths.session_dirs():
        if os.path.basename(directory) != paths._safe_session_id(session_id):
            continue
        day_key = os.path.basename(os.path.dirname(directory))
        day = ("%s-%s-%s" % (day_key[:4], day_key[4:6], day_key[6:])
               if len(day_key) == 8 else day_key)
        rows = _read_rows(session_id, day=day)
        if rows:
            candidates.append((directory, rows[-1]))
    if not candidates:
        return {}
    directory, rec = sorted(candidates, key=lambda x: x[0])[-1]
    day_key = os.path.basename(os.path.dirname(directory))
    day = ("%s-%s-%s" % (day_key[:4], day_key[4:6], day_key[6:])
           if len(day_key) == 8 else day_key)
    return {
        "session_id": session_id,
        "date": day,
        "turn_index": rec.get("turn_index"),
        "query": rec.get("query"),
        "tag": rec.get("tag"),
        "branch": rec.get("branch"),
        "aborted": bool(rec.get("aborted")),
    }


def find_turn_by_index(session_id: str, date: str, turn_index: int) -> dict:
    for rec in _read_rows(session_id, day=date):
        if rec.get("turn_index") == turn_index:
            return rec
    return {}


def read_turn(session_id: str, date: str, turn_index: int) -> dict:
    return find_turn_by_index(session_id, date, turn_index)


def find_turn(session_id: str, query: str, days: int = 7) -> dict:
    for offset in range(days):
        day = (datetime.now() - timedelta(days=offset)).strftime("%Y-%m-%d")
        rows = _read_rows(session_id, day=day)
        for rec in reversed(rows):
            if rec.get("query") == query and not rec.get("aborted"):
                return {
                    "session_id": session_id,
                    "date": day,
                    "turn_index": rec.get("turn_index"),
                    "query": rec.get("query"),
                    "tag": rec.get("tag"),
                    "branch": rec.get("branch"),
                }
    return {}


def read_chunks(session_id: str, date: str = "", turn_index: int | None = None,
                step: int | None = None) -> list[dict]:
    return sidecar.read_chunks(session_id, day=date, turn_index=turn_index, step=step)
