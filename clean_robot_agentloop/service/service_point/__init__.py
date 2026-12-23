"""service_point 服务：维护 schema / prompt / executor。"""
from __future__ import annotations

from pathlib import Path

from common.prompts import load_prompt_file

from .schema import SERVICE_POINT_ARGS_SCHEMA

PROMPT_PATH = Path(__file__).with_name("prompt.md")
ARGS_SCHEMA = SERVICE_POINT_ARGS_SCHEMA


def load_prompt() -> str:
    return load_prompt_file(PROMPT_PATH)


# 导入 executor 触发 service_point 注册到 ops 注册表。
from .executor import execute_service_point  # noqa: E402,F401

__all__ = [
    "ARGS_SCHEMA",
    "SERVICE_POINT_ARGS_SCHEMA",
    "PROMPT_PATH",
    "load_prompt",
    "execute_service_point",
]
