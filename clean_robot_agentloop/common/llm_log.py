"""独立 LLM 原始请求/响应日志（JSONL，默认 data/logs/llm_raw.jsonl）。

用于排查 JSON 解析失败、空输出、reasoning token 截断和耗时问题；
不写 API Key / Authorization header。
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

from common.config import get_config, resolve_path
from common.logging import get_logger

logger = get_logger("common.llm_log")
_lock = threading.RLock()


def _cfg() -> dict:
    return ((get_config("agent") or {}).get("llm_raw_log") or {})


def raw_log_path() -> str:
    override = os.environ.get("AGENTLOOP_LLM_RAW_LOG")
    if override:
        return str(Path(override))
    path = _cfg().get("path") or "data/logs/llm_raw.jsonl"
    return str(resolve_path(path))


def is_enabled() -> bool:
    if os.environ.get("AGENTLOOP_LLM_RAW_LOG"):
        return True
    return bool(_cfg().get("enabled", True))


def write_llm_exchange(record: dict, *, transport=None) -> None:
    """追加写入一次原始请求/响应；mock transport 默认不写，除非显式设置 env。"""
    if not is_enabled():
        return
    if transport is not None and (
            bool(getattr(transport, "is_mock", False))
            or transport.__class__.__name__ == "MockLLMClient"):
        if not os.environ.get("AGENTLOOP_LLM_RAW_LOG"):
            return
    path = raw_log_path()
    payload = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        **dict(record or {}),
    }
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with _lock:
            with open(path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("[LLMLog] write failed: %s", exc)
