"""Prompt 文件读取与占位渲染：统一 UTF-8 读取，动态内容用 $var / ${var} 占位。"""
from __future__ import annotations

import string
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

from common.config import project_root
from common.logging import get_logger

logger = get_logger("common.prompts")

_LOCK = threading.RLock()
_CACHE: dict[str, tuple[str, str]] = {}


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
    path = project_root() / "prompts" / filename
    key = str(path)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached and cached[0] == key:
            return cached[1]
    text = load_prompt_file(path, default=default)
    with _LOCK:
        _CACHE[key] = (key, text)
    return text


def reset_prompt_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def placeholders(text: str) -> set[str]:
    """提取 string.Template 的 $var / ${var} 占位名，忽略 $$ 转义。"""
    found = set()
    for match in string.Template.pattern.finditer(text or ""):
        name = match.group("named") or match.group("braced")
        if name:
            found.add(name)
    return found


def format_placeholder_value(value) -> str:
    if value is None:
        return "无"
    text = str(value).strip()
    return text if text else "无"


def _placeholder_value(value) -> str:
    return format_placeholder_value(value)


def check_placeholders(
    name: str,
    text: str,
    values: dict | None = None,
    *,
    allow_extra: bool = False,
) -> tuple[bool, list[str], dict[str, str]]:
    """校验模板占位符与传入变量是否匹配（sign_check），返回 (ok, problems, normalized_values)。"""
    ctx = {key: _placeholder_value(value)
           for key, value in dict(values or {}).items()}
    declared = placeholders(text)
    missing = sorted(declared - set(ctx))
    extra = sorted(set(ctx) - declared)
    problems: list[str] = []
    if missing:
        problems.append("缺少占位参数：%s" % ",".join(missing))
    if extra and not allow_extra:
        problems.append("提供了未声明的占位参数：%s" % ",".join(extra))
    return (not problems), problems, ctx


def fill_placeholders(name: str, text: str, ctx: dict[str, str]) -> str:
    """用已通过 check_placeholders 的变量填充模板（fill_sign）。"""
    try:
        return string.Template(text).substitute(ctx)
    except (KeyError, ValueError) as exc:
        raise ValueError("[Prompts] %s 渲染失败：%s" % (name, exc)) from exc


def render_with_resolvers(
    name: str,
    text: str,
    steps: Iterable[tuple[str, Callable[[], Any]]],
) -> str:
    """按 steps 顺序只对模板声明了的占位符求值并移除，再一次性完成替换。"""
    pending = sorted(placeholders(text))
    values: dict[str, str] = {}
    for key, resolver in steps:
        if key not in pending:
            continue
        values[key] = format_placeholder_value(resolver())
        pending.remove(key)
    if pending:
        raise ValueError(
            "[Prompts] %s 存在未填充的占位符：%s" % (name, ",".join(pending)))
    return fill_placeholders(name, text, values)


def render_text(name: str, text: str, values: dict | None = None, *,
                strict: bool = True, allow_extra: bool = False) -> str:
    """渲染 $var / ${var} 占位；strict 同时拦截缺失和多余占位参数；空值显式写无。"""
    ok, problems, ctx = check_placeholders(
        name, text, values, allow_extra=allow_extra)
    if not ok:
        message = "[Prompts] %s %s" % (name, "；".join(problems))
        if strict:
            raise ValueError(message)
        logger.warning(message)
        if any(p.startswith("缺少占位参数") for p in problems):
            return text
    try:
        return fill_placeholders(name, text, ctx)
    except ValueError as exc:
        if strict:
            raise
        logger.warning(str(exc))
        return text


def render_prompt(name: str, values: dict | None = None, *,
                  default: str = "", strict: bool = True,
                  allow_extra: bool = False) -> str:
    return render_text(name, load_prompt(name, default), values,
                       strict=strict, allow_extra=allow_extra)
