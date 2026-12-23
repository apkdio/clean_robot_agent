"""Op 参数校验 harness：各 Stage 注册校验函数，AgentLoop Stage 统一调用。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from common.logging import get_logger

logger = get_logger("validation")

PASS = True

VALIDATORS: list[dict] = []
_BY_OP: dict[str, Callable] = {}
_ENTRY_BY_OP: dict[str, dict] = {}


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str = ""
    field: str | None = None
    retryable: bool = True


@dataclass(frozen=True)
class OpValidationResult:
    ok: bool = True
    normalized_args: dict | None = None
    issues: tuple[ValidationIssue, ...] = field(default_factory=tuple)

    @property
    def retryable(self) -> bool:
        return bool(self.issues) and all(i.retryable for i in self.issues)

    @classmethod
    def pass_(cls, args: dict | None = None) -> "OpValidationResult":
        return cls(ok=True, normalized_args=args)

    @classmethod
    def fail(cls, issues: list[ValidationIssue] | tuple[ValidationIssue, ...]
             ) -> "OpValidationResult":
        return cls(ok=False, issues=tuple(issues))


def register(op_name: str, validator: Callable, *, stage: str = "") -> None:
    """把某个 Stage 的 op 校验函数注册进统一列表（同 op 覆盖并告警）。"""
    name = str(op_name or "").strip()
    if not name:
        raise ValueError("校验器 op_name 不能为空")
    if not callable(validator):
        raise ValueError("校验器必须是可调用对象：%r" % op_name)
    entry = {"op": name, "stage": str(stage or ""), "validator": validator}
    old = _ENTRY_BY_OP.get(name)
    if old is not None and old["validator"] is not validator:
        logger.warning("[Validation] op=%s 重复注册，覆盖旧校验器（stage=%s）",
                       name, stage)
        VALIDATORS[VALIDATORS.index(old)] = entry
    else:
        VALIDATORS.append(entry)
    _BY_OP[name] = validator
    _ENTRY_BY_OP[name] = entry


def get_validator(op_name: str) -> Callable | None:
    return _BY_OP.get(op_name)


def registered_ops() -> tuple[str, ...]:
    return tuple(_BY_OP.keys())


class OpValidationHarness:
    """按 op 名分派校验器；纯校验、只读、无副作用。"""

    def __init__(self, validators: dict[str, Callable] | None = None):
        self._validators = (dict(validators) if validators is not None
                            else dict(_BY_OP))

    @property
    def validators(self) -> dict[str, Callable]:
        return dict(self._validators)

    def has(self, op_name: str) -> bool:
        return str(op_name or "") in self._validators

    def validate(self, op_name: str, args: dict | None,
                 ctx: Any = None) -> OpValidationResult:
        name = str(op_name or "")
        args = dict(args) if isinstance(args, dict) else {}
        fn = self._validators.get(name)
        if fn is None:
            return OpValidationResult.fail([
                ValidationIssue(
                    code="unknown_op",
                    message="未注册的操作校验器：%s" % (name or "(空)"),
                    retryable=False,
                )
            ])
        try:
            result = fn(args, ctx)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[Validation] op=%s validator failed: %s",
                           name, type(exc).__name__)
            return OpValidationResult.fail([
                ValidationIssue(
                    code="op_validator_error",
                    message="操作校验器执行异常：%s" % type(exc).__name__,
                    retryable=False,
                )
            ])
        if result is PASS or result is True:
            return OpValidationResult.pass_(args)
        if result is False:
            return OpValidationResult.fail([
                ValidationIssue(code="invalid_args", message="参数校验未通过")
            ])
        if isinstance(result, OpValidationResult):
            normalized = (dict(result.normalized_args)
                          if isinstance(result.normalized_args, dict) else args)
            issues = tuple(result.issues)
            return OpValidationResult(ok=result.ok,
                                      normalized_args=normalized,
                                      issues=issues)
        logger.warning("[Validation] op=%s validator returned unsupported type=%s",
                       name, type(result).__name__)
        return OpValidationResult.fail([
            ValidationIssue(
                code="op_validator_error",
                message="操作校验器返回类型非法：%s" % type(result).__name__,
                retryable=False,
            )
        ])
