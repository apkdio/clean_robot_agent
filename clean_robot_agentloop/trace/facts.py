"""把 trace 事实裁成短标量/短列表，避免长文本进入主 trace。"""
from __future__ import annotations

MAX_STRING = 200
MAX_DEPTH = 6


def trim(value, max_str: int = MAX_STRING, depth: int = 0,
         max_depth: int = MAX_DEPTH):
    if depth > max_depth:
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_str else value[:max_str] + "…"
    if isinstance(value, dict):
        return {str(k): trim(v, max_str, depth + 1, max_depth)
                for k, v in value.items()
                if str(k) not in ("prompt", "messages", "system", "reasoning",
                                  "authorization", "api_key", "robot_key")}
    if isinstance(value, (list, tuple)):
        items = [trim(v, max_str, depth + 1, max_depth) for v in value]
        return items[:50]
    return str(value)[:max_str]


def to_facts(value) -> dict:
    if not isinstance(value, dict):
        return {}
    out = {}
    for key, val in value.items():
        if val is None:
            continue
        if isinstance(val, (dict, list, tuple)):
            out[str(key)] = trim(val)
        else:
            out[str(key)] = trim(val)
    return out
