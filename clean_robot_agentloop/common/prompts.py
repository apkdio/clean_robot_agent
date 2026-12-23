"""Prompt 文件读取：prompts/<name>.md，UTF-8。"""
from __future__ import annotations

from common.config import project_root


def load_prompt(name: str, default: str = "") -> str:
    filename = name if name.endswith(".md") else name + ".md"
    path = project_root() / "prompts" / filename
    if not path.is_file():
        return default
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return default
