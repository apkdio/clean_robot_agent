"""Trace v5 闭集：仅覆盖当前 Loop 版本（DecisionLoop / OpsLoop / Retrieval / Generation）。"""
from __future__ import annotations

TRACE_VERSION = 5

# 当前 Loop 版本活跃 trace 节点；旧算法阶段节点不再登记。
TRACE_NODE_LABELS = {
    "stage.inject_guard": "阶段：注入守卫",
    "stage.record_user": "阶段：记录用户消息",
    "stage.decision_loop": "阶段：DecisionLoop",
    "decision_loop.decision": "主决策",
    "stage.ops_loop": "阶段：OpsLoop",
    "ops_loop.decision": "Ops 决策",
    "ops.exec": "工具执行",
    "ops.step": "工具内部步骤",
    "retrieval.search": "检索",
    "stage.generate": "阶段：生成",
    "generate": "生成输出",
}

TRACE_NODE_STATUSES = ("ok", "hit", "skipped", "degraded", "error", "miss")
TRACE_NODE_KINDS = ("stage", "step", "action", "decision")

# 最终出口闭集：一轮完成后 branch 唯一，由 Stage 显式写入。
BRANCHES = (
    "block_inject",
    "safety_alert",
    "chitchat",
    "refuse",
    "clarify",
    "structured",
    "answer",
)

# 过程行为事件闭集：一轮可记录多个，顺序保存在 tags。
BEHAVIOR_TAGS = (
    "block_inject",
    "stop_use_safety",
    "refuse_offtopic",
    "fallback_refuse",
    "chitchat",
    "ask_clarify",
    "structured_answer",
    "retrieve_answer",
)

# 主行为 tag -> 最终 branch 的映射；Stage 用 set_outcome 显式落 branch。
BEHAVIOR_BY_TAG = {
    "block_inject": "block_inject",
    "stop_use_safety": "safety_alert",
    "refuse_offtopic": "refuse",
    "fallback_refuse": "refuse",
    "chitchat": "chitchat",
    "ask_clarify": "clarify",
    "structured_answer": "structured",
    "retrieve_answer": "answer",
}

DECISION_LOOP_STATES = (
    "safety_stop", "chitchat", "refuse", "execute_ops",
    "knowledge_search", "invalid",
)

DECISION_LOOP_ATTEMPT_STATUSES = (
    "ok", "aborted", "invalid_json", "invalid_schema",
    "invalid_state", "provider_error",
)

OPS_LOOP_STATES = ("answer", "invalid", "handoff")

OPS_LOOP_ATTEMPT_STATUSES = (
    "answer",
    "direct_reply",
    "op_reply",
    "op_error",
    "last_turn_args",
    "invalid_json",
    "invalid_schema",
    "invalid_state",
    "handoff",
    "not_mine",
    "invalid_result",
    "aborted",
)

OPS_LOOP_STOP_REASONS = (
    "sufficient",
    "max_attempts",
    "tool_error",
    "handoff",
    "aborted",
    "invalid_state",
    "provider_timeout",
    "provider_rate_limit",
    "provider_network",
    "provider_auth",
    "provider_error",
    "missing_api_key",
    "missing_base_url",
    "missing_model",
)

ROUTE_OPS_OUTCOMES = ("answer", "reply", "error", "refuse", "handoff")

FILTER_REASONS = (
    "low_score", "irrelevant", "inject_filtered", "duplicate",
    "domain_mismatch", "empty",
)

MAIN_DOMAIN_REASONS = ("explicit_robot", "context_robot", "chitchat",
                       "offtopic", "ambiguous")
SAFETY_REASONS = ("danger_signal", "no_danger_signal")
REWRITE_REASONS = ("none", "coreference", "typo", "normalization",
                   "context_completion")
OPS_REASONS = ("llm_selected", "none")
EMOTION_REASONS = ("no_negative_signal", "negative_signal")

VALIDATION_ERRORS = (
    "unknown_op",
    "invalid_args",
    "state_conflict",
    "safety_priority",
    "missing_ops",
    "missing_answer",
    "answer_ops_conflict",
    "invalid_json",
    "invalid_schema",
    "invalid_state",
    "answer_args_conflict",
    "missing_answer_or_args",
)

FALLBACK_REASONS = (
    "provider_timeout", "provider_rate_limit", "provider_network",
    "provider_auth", "provider_error",
    "missing_api_key", "missing_base_url", "missing_model",
    "invalid_json", "invalid_schema", "invalid_state", "invalid_args",
    "validation_error", "max_attempts", "aborted", "tool_error",
    "op_not_recognized",
)

REASON_SOURCES = ("llm", "validator", "budget", "tool", "system")

REASON_SETS = {
    "domain": MAIN_DOMAIN_REASONS,
    "safety": SAFETY_REASONS,
    "rewrite": REWRITE_REASONS,
    "ops": OPS_REASONS,
    "emotion": EMOTION_REASONS,
    "validation": VALIDATION_ERRORS,
    "filter": FILTER_REASONS,
    "fallback": FALLBACK_REASONS,
    "reason_source": REASON_SOURCES,
    "branch": BRANCHES,
    "behavior_tag": BEHAVIOR_TAGS,
    "decision_loop_state": DECISION_LOOP_STATES,
    "decision_loop_attempt": DECISION_LOOP_ATTEMPT_STATUSES,
    "ops_loop_state": OPS_LOOP_STATES,
    "ops_loop_attempt": OPS_LOOP_ATTEMPT_STATUSES,
    "ops_loop_stop": OPS_LOOP_STOP_REASONS,
    "route_ops_outcome": ROUTE_OPS_OUTCOMES,
}

# 主 trace 中允许出现的顶层事实块（Loop 版本）。
FACT_BLOCKS = (
    "understanding", "context", "llm_calls", "decision_loop", "ops_loop",
    "retrieval", "route", "answer",
)


def is_valid_reason(group: str, value: str | None) -> bool:
    if value is None:
        return True
    return value in REASON_SETS.get(group, ())
