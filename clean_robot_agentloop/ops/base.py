"""Ops 执行器契约与注册表；与 validation/ 对应，统一注册、统一分派。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from common.logging import get_logger

if TYPE_CHECKING:
    from stages.contracts import Handoff

logger = get_logger("ops")


@dataclass(frozen=True)
class OpReply:
    """执行器返回：直接文本回复，或带前缀文本的 handoff。"""

    text: str = ""
    handoff: Handoff | None = None
    behavior: str | None = None
    behavior_detail: dict | None = None
    trace: dict | None = None

    def __post_init__(self):
        if self.handoff is None:
            return
        # 延迟导入：避免 ops 单独 import 时触发 stages/__init__ 的循环依赖。
        from stages.contracts import Handoff
        if not isinstance(self.handoff, Handoff):
            raise TypeError("OpReply.handoff 必须是 Handoff")


@dataclass(frozen=True)
class NotMine:
    """执行器判断该 op 不归自己处理，交给 dispatch 做兜底分流。"""

    reason: str = ""


@dataclass(frozen=True)
class OpError:
    """执行器校验/业务失败：可重试错误应由 ops loop 作为 observation 回填给模型。"""

    code: str
    message: str
    retryable: bool = True
    details: dict | None = None


OpExecResult = OpReply | NotMine | OpError

EXECUTORS: list[dict] = []
_BY_OP: dict[str, Callable] = {}
_ENTRY_BY_OP: dict[str, dict] = {}


def register(op_name: str, executor: Callable, *, stage: str = "") -> None:
    """把某个 Stage/业务模块的执行器注册进统一列表（同 op 覆盖并告警）。"""
    name = str(op_name or "").strip()
    if not name:
        raise ValueError("执行器 op_name 不能为空")
    if not callable(executor):
        raise ValueError("执行器必须是可调用对象：%r" % op_name)
    entry = {"op": name, "stage": str(stage or ""), "executor": executor}
    old = _ENTRY_BY_OP.get(name)
    if old is not None and old["executor"] is not executor:
        logger.warning("[Ops] op=%s 重复注册，覆盖旧执行器（stage=%s）",
                       name, stage)
        EXECUTORS[EXECUTORS.index(old)] = entry
    else:
        EXECUTORS.append(entry)
    _BY_OP[name] = executor
    _ENTRY_BY_OP[name] = entry


def get_executor(op_name: str) -> Callable | None:
    return _BY_OP.get(op_name)


def registered_ops() -> tuple[str, ...]:
    return tuple(_BY_OP.keys())


class ExecutorRegistry:
    """按 op 名查执行器的注册表；默认使用全局注册列表，测试可注入。"""

    def __init__(self, executors: dict[str, Callable] | None = None):
        self._executors = (dict(executors) if executors is not None
                           else dict(_BY_OP))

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
