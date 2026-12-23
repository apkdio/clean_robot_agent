"""Prompt 文件读取：统一 UTF-8 读取和去空白，不做占位渲染。"""
from __future__ import annotations

from pathlib import Path

from common.config import project_root


def load_prompt_file(path: str | Path, default: str = "") -> str:
    file_path = Path(path)
    if not file_path.is_file():
        return default
    try:
        return file_path.read_text(encoding="utf-8").strip()
    except OSError:
        return default


def load_prompt(name: str, default: str = "") -> str:
    filename = name if name.endswith(".md") else name + ".md"
    return load_prompt_file(project_root() / "prompts" / filename, default=default)
