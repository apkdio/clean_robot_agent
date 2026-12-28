"""真实模型轨道公共设施：OpenRouter 配置、请求预算计数、单次调用守卫。

预算口径：一次 provider.complete = 一次真实 HTTP 请求。
为了严格不超限：
  - 关闭传输层重试（max_retries=0）与 OpenAI SDK 内部重试（max_retries=0）；
  - 每条用例一个 SingleCallProvider，第二次调用直接返回 provider_error，不发请求；
  - 进程级 RequestBudget 默认上限 40（可用 AGENTLOOP_EVAL_REQUEST_CAP 覆盖）。
"""
from __future__ import annotations

import os
from typing import Any

from evals import _harness as H

DEFAULT_REQUEST_CAP = 40


class BudgetExceeded(RuntimeError):
    pass


class RequestBudget:
    def __init__(self, cap: int = DEFAULT_REQUEST_CAP):
        self.cap = max(0, int(cap))
        self.used = 0
        self.entries: list[dict] = []

    @property
    def remaining(self) -> int:
        return max(0, self.cap - self.used)

    def consume(self, label: str = "") -> None:
        if self.used >= self.cap:
            raise BudgetExceeded(
                f"真实模型请求预算耗尽：已用 {self.used}/{self.cap}（{label}）")
        self.used += 1
        self.entries.append({"n": self.used, "label": label})


_BUDGET: RequestBudget | None = None


def default_cap() -> int:
    raw = os.environ.get("AGENTLOOP_EVAL_REQUEST_CAP", str(DEFAULT_REQUEST_CAP))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return DEFAULT_REQUEST_CAP


def start_budget(cap: int | None = None) -> RequestBudget:
    """开始一次评测运行的进程级请求预算（run_evals 开头调用一次）。"""
    global _BUDGET
    _BUDGET = RequestBudget(cap if cap is not None else default_cap())
    return _BUDGET


def get_budget() -> RequestBudget:
    return _BUDGET if _BUDGET is not None else start_budget()


def ensure_budget_fits(planned: int, budget: RequestBudget | None = None) -> None:
    budget = budget or get_budget()
    if planned > budget.remaining:
        raise BudgetExceeded(
            f"计划 {planned} 次真实请求，超过剩余预算 {budget.remaining}/{budget.cap}")


def model_ready() -> tuple[bool, str]:
    from common.config import get_loop_config

    loop = get_loop_config() or {}
    base_url = str(loop.get("base_url") or "").strip()
    model = str(loop.get("model") or "").strip()
    env_name = str(loop.get("api_key_env") or "").strip()
    if not base_url:
        return False, "config/agent.yaml 未配置 loop.base_url"
    if not model:
        return False, "config/agent.yaml 未配置 loop.model"
    if env_name and not os.environ.get(env_name):
        return False, f"环境变量 {env_name} 未设置（在项目根 .env 配置 robot_key 后重试）"
    return True, ""


def _client_factory(api_key: str, base_url: str, timeout_s: float):
    from openai import OpenAI

    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_s,
                  max_retries=0)


class BudgetedTransport:
    """包一层 transport.complete/stream，每次调用消耗 1 次真实请求预算。"""

    is_mock = False

    def __init__(self, inner: Any, budget: RequestBudget, label: str = ""):
        self.inner = inner
        self.budget = budget
        self.label = label

    def complete(self, messages, **kwargs):
        self.budget.consume(self.label)
        return self.inner.complete(messages, **kwargs)

    def stream(self, messages, **kwargs):
        self.budget.consume(self.label)
        return self.inner.stream(messages, **kwargs)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def build_real_provider(label: str = "real", budget: RequestBudget | None = None):
    """按 config/agent.yaml 的 loop 配置构造 OpenRouter LoopProvider（重试全部关闭）。"""
    from common.config import get_loop_config
    from provider.loop_provider import LoopProvider
    from provider.transport import OpenRouterTransport

    loop = dict(get_loop_config() or {})
    transport = OpenRouterTransport(
        api_key_env=str(loop.get("api_key_env") or ""),
        base_url=str(loop.get("base_url") or ""),
        model=str(loop.get("model") or ""),
        max_retries=0,
        retry_base_delay=0.0,
        client_factory=_client_factory,
    )
    budget = budget or get_budget()
    wrapped = BudgetedTransport(transport, budget, label=label)
    return LoopProvider(transport=wrapped, config=loop)


class SingleCallProvider:
    """每条用例最多一次真实模型调用；第二次调用直接失败，不发请求。"""

    def __init__(self, inner: Any):
        self.inner = inner
        self.calls = 0
        self.config = getattr(inner, "config", None)
        self.provider_name = getattr(inner, "provider_name", "loop")

    def run(self, spec, messages=None, *, loop_context=None, stop_check=None,
            on_chunk=None):
        if self.calls >= 1:
            from provider.types import LoopOutcome

            return LoopOutcome(
                ok=False, error="eval_single_call_limit",
                stop_reason="invalid_state", degraded=True,
                validation={"ok": False, "state": "invalid",
                            "errors": ["eval_single_call_limit"]},
            )
        self.calls += 1
        return self.inner.run(spec, messages, loop_context=loop_context,
                              stop_check=stop_check, on_chunk=on_chunk)


def real_eval_overrides(track: str, planned_requests: int,
                        budget: RequestBudget | None = None, **extra) -> dict:
    """写进基线 env.eval 的评测口径：模型调用限制与计划请求数。"""
    budget = budget or get_budget()
    data = {
        "track": track,
        "planned_requests": int(planned_requests),
        "request_budget_cap": int(budget.cap),
        "transport_max_retries": 0,
        "sdk_max_retries": 0,
        "single_call_per_case": True,
    }
    data.update(extra)
    return data


def budget_guard(track: str, planned: int) -> RequestBudget:
    budget = get_budget()
    ensure_budget_fits(planned, budget)
    print(f"  [预算] {track} 计划 {planned} 次真实请求 · 剩余 {budget.remaining}/{budget.cap}")
    return budget


def skip_if_unavailable(track: str) -> bool:
    """真实模型轨统一门控：未加 --e2e 或缺模型配置时跳过并返回 True。"""
    if not H.E2E:
        H._skip(f"{track} 会调用真实模型（加 --e2e 运行）")
        return True
    ready, reason = model_ready()
    if not ready:
        H._skip(f"{track} 真实模型未就绪：{reason}")
        return True
    return False


# 基础设施类失败（与模型/分支语义无关）：不进语义回归门，只计入 infra_errors。
INFRA_REFUSE_CODES = frozenset({
    "provider_timeout", "provider_network", "provider_rate_limit",
    "provider_auth", "provider_error", "missing_api_key",
    "missing_base_url", "missing_model", "eval_single_call_limit",
})
_FAILURE_KINDS = ("ok", "infra_error", "model_fail", "tool_fail",
                  "semantic_fail", "exception")


def classify_agent_failure(record: dict, problems: list[str], *,
                           exception: BaseException | None = None,
                           aborted: bool = False) -> str:
    """context 轨失败归因：infra_error / model_fail / semantic_fail / exception。"""
    if exception is not None:
        return "exception"
    if aborted:
        return "exception"
    agent = record.get("agent_loop") or {}
    refuse = agent.get("refuse_reason")
    if refuse in INFRA_REFUSE_CODES:
        return "infra_error"
    if agent.get("state") == "invalid":
        return "model_fail"       # invalid_json/schema/state/max_attempts：模型输出没接住
    if problems:
        return "semantic_fail"    # 状态机合法但状态/工具与期望不符（含分支选错）
    return "ok"


def classify_ops_failure(record: dict, problems: list[str], *,
                         exception: BaseException | None = None,
                         aborted: bool = False) -> str:
    """参数提取轨失败归因：infra_error / model_fail / tool_fail / semantic_fail / exception。"""
    if exception is not None:
        return "exception"
    if aborted:
        return "exception"
    ops = record.get("ops_loop") or {}
    refuse = ops.get("refuse_reason")
    stop = ops.get("stop_reason")
    statuses = [a.get("status") for a in (ops.get("attempt_log") or [])]
    if refuse == "eval_single_call_limit" and any(
            s in ("invalid_json", "invalid_schema", "invalid_state",
                  "op_error") for s in statuses):
        return "model_fail"       # 首轮输出非法/参数错才触发第二轮，单次守卫兜底
    if refuse in INFRA_REFUSE_CODES:
        return "infra_error"
    if refuse == "tool_error" or stop == "tool_error":
        return "tool_fail"
    if ops.get("state") == "invalid" or refuse:
        return "model_fail"
    if stop in ("max_attempts", "invalid_state"):
        return "model_fail"
    route_ops = (record.get("route") or {}).get("ops") or {}
    if route_ops.get("outcome") == "error":
        return "tool_fail"
    if problems:
        return "semantic_fail"
    return "ok"


def repeat_arg() -> int:
    """--repeat N：同一用例重复 N 次，用来观测真模型随机波动（消耗 N 倍请求预算）。"""
    raw = H.arg_value("--repeat")
    if not raw:
        return 1
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ValueError("--repeat 必须是 1-5 的整数")
    if not 1 <= value <= 5:
        raise ValueError("--repeat 必须是 1-5 的整数")
    return value


def aggregate_repeats(repeats: list[dict]) -> tuple[list[str], str, bool]:
    """聚合同一用例的多次重复：返回 (problems, kind, unstable)。

    - 任一次语义失败 → 取第一个非 infra 失败的 kind，problems 带「第 i 次」前缀；
    - 失败全部是 infra_error → kind=infra_error（不进入语义回归门）；
    - 多次输出结果不完全一致 → unstable=True。
    """
    import json

    bad = [item for item in repeats if item.get("problems")]
    non_infra = [item for item in bad if item.get("kind") != "infra_error"]
    if not bad:
        kind = "ok"
    elif not non_infra:
        kind = "infra_error"
    else:
        kind = non_infra[0].get("kind") or "semantic_fail"
    problems: list[str] = []
    multi = len(repeats) > 1
    for index, item in enumerate(repeats, 1):
        if not item.get("problems"):
            continue
        prefix = f"第{index}次：" if multi else ""
        problems.extend(prefix + str(p) for p in item["problems"])
    signatures = set()
    for item in repeats:
        actual = item.get("actual") or {}
        try:
            payload = json.dumps(actual, ensure_ascii=False, sort_keys=True,
                                 default=str)
        except Exception:  # noqa: BLE001
            payload = repr(actual)
        signatures.add((payload, item.get("kind")))
    return problems, kind, len(signatures) > 1


def temperature_warning() -> str:
    """真实模型轨建议 temperature=0；配置非 0 时提示，避免把随机波动当回归。"""
    from common.config import get_loop_config

    loop = get_loop_config() or {}
    try:
        temp = float(loop.get("temperature", 0.0) or 0.0)
    except (TypeError, ValueError):
        temp = -1.0
    if temp != 0.0:
        return f"config loop.temperature={loop.get('temperature')!r} ≠ 0：真实模型轨建议 0 以降低随机干扰"
    return ""


class HistorySink:
    """静态历史夹具：只读 history，不回放前缀、不落盘，保证一条用例一次模型请求。"""

    def __init__(self, history: list[dict] | None = None):
        self.history = [dict(item) for item in (history or [])
                        if isinstance(item, dict)]

    def get_recent(self, session_id: str = "", n: int | None = None) -> list[dict]:
        rows = [dict(item) for item in self.history]
        if n and n > 0:
            rows = rows[-n:]
        return rows

    def append_message(self, *args, **kwargs) -> None:  # pragma: no cover - 只读夹具
        return None


def _norm_scalar(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        import re

        return re.sub(r"\s+", "", value).strip().casefold()
    return value


def _norm_deep(value):
    if isinstance(value, dict):
        return {str(k): _norm_deep(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_norm_deep(v) for v in value]
    return _norm_scalar(value)


def _list_sig(items: list) -> list[str]:
    import json

    return sorted(json.dumps(_norm_deep(item), ensure_ascii=False, sort_keys=True)
                  for item in items)


def value_matches(actual, expected) -> bool:
    """期望值匹配：dict 做子集匹配；字符串忽略空白/大小写；list 忽略顺序。"""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(key in actual and value_matches(actual[key], want)
                   for key, want in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return False
        return _list_sig(actual) == _list_sig(expected)
    if isinstance(expected, bool) or isinstance(actual, bool):
        return actual is expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return float(actual) == float(expected)
    if isinstance(expected, str):
        return isinstance(actual, str) and _norm_scalar(actual) == _norm_scalar(expected)
    return actual == expected


def subset_mismatches(actual: dict, expected: dict) -> dict:
    """返回期望子集中没有对上的字段：{key: (期望, 实际)}。"""
    if not isinstance(actual, dict):
        return {key: (want, actual) for key, want in expected.items()}
    return {key: (want, actual.get(key)) for key, want in expected.items()
            if not value_matches(actual.get(key), want)}
