"""服务清单条目：把工具契约、执行器与参数校验器绑定到一个名字上。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class ServiceManifest:
    name: str
    module: Any
    tool: type
    executor: Callable
    validator: Callable | None = None
    supports_direct_reply: bool = False
