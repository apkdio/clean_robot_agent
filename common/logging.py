"""轻量日志入口；日志只输出摘要，不输出密钥和完整请求体。"""
from __future__ import annotations

import logging


def get_logger(name: str = "agentloop") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
        logger.addHandler(handler)
    if not logger.level:
        logger.setLevel(logging.INFO)
    return logger
