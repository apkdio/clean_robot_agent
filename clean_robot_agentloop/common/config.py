"""读取独立项目的 YAML 配置，不依赖外层 clean_robot_agent。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_root() -> Path:
    return PROJECT_ROOT


def config_path(name: str = "agent") -> Path:
    return PROJECT_ROOT / "config" / f"{name}.yaml"


def load_yaml(name: str = "agent") -> dict:
    path = config_path(name)
    if not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def get_config(name: str = "agent") -> dict:
    return load_yaml(name)


def get_loop_config() -> dict:
    return (get_config("agent").get("loop") or {})


def get_trace_config() -> dict:
    return (get_config("agent").get("trace") or {})


def get_context_config() -> dict:
    return (get_config("agent").get("context") or {})


def get_decision_config() -> dict:
    return (get_config("agent").get("decision") or {})


def get_safety_config() -> dict:
    return (get_config("agent").get("safety") or {})


def get_migration_config() -> dict:
    return (get_config("agent").get("migration") or {})


def resolve_path(value: str | os.PathLike, *, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base or PROJECT_ROOT) / path


def env_value(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default
