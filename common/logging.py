"""轻量日志入口；控制台 + 按模块/日期滚动文件日志，不输出密钥和完整请求体。"""
from __future__ import annotations

import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_BACKUP_COUNT = 2
_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


class _BelowWarningFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno < logging.WARNING


def _log_root_dir() -> Path:
    override = os.environ.get("AGENTLOOP_LOG_DIR")
    if override:
        return Path(override)
    return _ROOT / "logs"


def _file_handler(name: str) -> logging.Handler | None:
    try:
        safe_name = str(name or "agentloop").replace("/", "_").replace("\\", "_")
        date_dir = _log_root_dir() / safe_name / datetime.now().strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            str(date_dir / (safe_name + ".log")),
            mode="a", encoding="utf-8",
            maxBytes=_LOG_MAX_BYTES, backupCount=_LOG_BACKUP_COUNT,
        )
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        return handler
    except OSError:
        return None


def get_logger(name: str = "agentloop") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        formatter = logging.Formatter(_LOG_FORMAT)
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        stdout_handler.addFilter(_BelowWarningFilter())
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(logging.WARNING)
        stderr_handler.setFormatter(formatter)
        logger.addHandler(stdout_handler)
        logger.addHandler(stderr_handler)
        file_handler = _file_handler(name)
        if file_handler is not None:
            logger.addHandler(file_handler)
    if not logger.level:
        logger.setLevel(logging.INFO)
    return logger
