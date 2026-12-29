"""读取独立项目的 YAML 配置，不依赖外层 clean_robot_agent。"""
from __future__ import annotations

import copy
import os
import threading
from pathlib import Path
from typing import Any

import yaml

from common.logging import get_logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = get_logger("common.config")
_CONFIG_CACHE: dict[str, tuple[int, int, dict]] = {}
_CONFIG_LOCK = threading.RLock()
_ENV_LOADED = False


def ensure_env_loaded(path: Path | None = None) -> dict[str, str]:
    """按需懒加载项目根目录 .env（线程安全，只执行一次），避免 import 副作用。"""
    global _ENV_LOADED
    if path is None:
        with _CONFIG_LOCK:
            if _ENV_LOADED:
                return {}
            _ENV_LOADED = True
            return load_env_file()
    return load_env_file(path)


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """加载项目根目录 .env（仅补未设置的 os.environ 变量，不覆盖已有环境变量）。"""
    env_path = Path(path) if path is not None else PROJECT_ROOT / ".env"
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return loaded
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if value[:1] in ("'", '"'):
            quote = value[0]
            end = value.find(quote, 1)
            value = value[1:end] if end > 0 else value[1:]
        else:
            # 去掉未加引号值的行内注释（前面必须有空白，避免破坏 key 内容）。
            for index, ch in enumerate(value):
                if ch == "#" and index > 0 and value[index - 1].isspace():
                    value = value[:index].rstrip()
                    break
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def project_root() -> Path:
    return PROJECT_ROOT


def config_path(name: str = "agent") -> Path:
    return PROJECT_ROOT / "config" / f"{name}.yaml"


def reset_config_cache() -> None:
    with _CONFIG_LOCK:
        _CONFIG_CACHE.clear()


def load_yaml(name: str = "agent") -> dict:
    ensure_env_loaded()
    path = config_path(name)
    if not path.is_file():
        return {}
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        key = str(path)
        with _CONFIG_LOCK:
            cached = _CONFIG_CACHE.get(key)
            if cached is not None and cached[:2] == signature:
                return copy.deepcopy(cached[2])
        try:
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as exc:  # noqa: BLE001
            logger.error("[Config] load %s failed: %s", path, exc)
            return {}
        if not isinstance(data, dict):
            logger.error("[Config] %s is not a mapping, fallback to {}", path)
            data = {}
        with _CONFIG_LOCK:
            _CONFIG_CACHE[key] = (signature[0], signature[1], copy.deepcopy(data))
        return data
    except OSError as exc:
        logger.warning("[Config] stat/read %s failed: %s", path, exc)
        return {}


def get_config(name: str = "agent") -> dict:
    return load_yaml(name)


def get_loop_config() -> dict:
    return (get_config("agent").get("loop") or {})


def require_config_value(section: str, key: str) -> Any:
    cfg = get_config("agent").get(section) or {}
    if key not in cfg or cfg[key] in (None, ""):
        raise ValueError("config/agent.yaml 缺少 %s.%s" % (section, key))
    return cfg[key]


def require_loop_value(key: str) -> Any:
    return require_config_value("loop", key)


def get_trace_config() -> dict:
    return (get_config("agent").get("trace") or {})


def get_context_config() -> dict:
    return (get_config("agent").get("context") or {})


def get_decision_config() -> dict:
    return (get_config("agent").get("decision") or {})


def resolve_path(value: str | os.PathLike, *, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base or PROJECT_ROOT) / path


def env_value(name: str, default: str | None = None) -> str | None:
    ensure_env_loaded()
    value = os.environ.get(name)
    return value if value not in (None, "") else default
