"""Ops 执行层契约与单表注册表。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from common.logging import get_logger

logger = get_logger("ops")


@dataclass(frozen=True)
class OpReply:
    """执行器返回：直接文本回复，或携带 trace/behavior 的回复。"""

    text: str = ""
    behavior: str | None = None
    behavior_detail: dict | None = None
    trace: dict | None = None
    need_llm: bool = True

    def __post_init__(self):
        if self.behavior is not None:
            from trace.schema import BEHAVIOR_BY_TAG
            if self.behavior not in BEHAVIOR_BY_TAG:
                raise ValueError("未登记的 executor behavior：%s" % self.behavior)


@dataclass(frozen=True)
class OpError:
    """执行器校验/业务失败：可重试错误应由 ops loop 作为 observation 回填给模型。"""

    code: str
    message: str
    retryable: bool = True
    details: dict | None = None


OpExecResult = OpReply | OpError

_REGISTRY: dict[str, dict] = {}


def register(op_name: str, executor: Callable, *, stage: str = "") -> None:
    """把某个 Stage/业务模块的执行器注册进统一注册表（同 op 覆盖并告警）。"""
    name = str(op_name or "").strip()
    if not name:
        raise ValueError("执行器 op_name 不能为空")
    if not callable(executor):
        raise ValueError("执行器必须是可调用对象：%r" % op_name)
    entry = {"op": name, "stage": str(stage or ""), "executor": executor}
    old = _REGISTRY.get(name)
    if old is not None and old["executor"] is not executor:
        logger.warning("[Ops] op=%s 重复注册，覆盖旧执行器（stage=%s）",
                       name, stage)
    _REGISTRY[name] = entry


def get_executor(op_name: str) -> Callable | None:
    entry = _REGISTRY.get(op_name)
    return entry["executor"] if entry is not None else None


def registered_ops() -> tuple[str, ...]:
    return tuple(_REGISTRY.keys())


def list_executors() -> list[dict]:
    return [dict(entry) for entry in _REGISTRY.values()]


class ExecutorRegistry:
    """按 op 名查执行器的注册表；默认使用全局注册表快照，测试可注入。"""

    def __init__(self, executors: dict[str, Callable] | None = None):
        self._executors = (
            dict(executors) if executors is not None
            else {name: entry["executor"] for name, entry in _REGISTRY.items()}
        )

    @property
    def executors(self) -> dict[str, Callable]:
        return dict(self._executors)

    def has(self, op_name: str) -> bool:
        return str(op_name or "") in self._executors

    def get(self, op_name: str) -> Callable | None:
        return self._executors.get(str(op_name or ""))

    def register(self, op_name: str, executor: Callable) -> None:
        name = str(op_name or "").strip()
        if not name:
            raise ValueError("执行器 op_name 不能为空")
        if not callable(executor):
            raise ValueError("执行器必须是可调用对象：%r" % op_name)
        self._executors[name] = executor
