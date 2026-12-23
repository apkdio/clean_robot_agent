"""knowledge_search 服务：维护 schema / prompt / executor（混合检索 search 接口）。"""
from __future__ import annotations

from pathlib import Path

from common.prompts import load_prompt_file

from .schema import KNOWLEDGE_SEARCH_ARGS_SCHEMA

PROMPT_PATH = Path(__file__).with_name("prompt.md")
ARGS_SCHEMA = KNOWLEDGE_SEARCH_ARGS_SCHEMA


def load_prompt() -> str:
    return load_prompt_file(PROMPT_PATH)


# 导入 executor 触发 knowledge_search 注册到 ops 注册表。
from .executor import execute_knowledge_search  # noqa: E402,F401

__all__ = [
    "ARGS_SCHEMA",
    "KNOWLEDGE_SEARCH_ARGS_SCHEMA",
    "PROMPT_PATH",
    "execute_knowledge_search",
    "load_prompt",
]
