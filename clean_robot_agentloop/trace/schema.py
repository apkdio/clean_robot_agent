"""Trace v5 的版本、节点与 reason 闭集。"""
from __future__ import annotations

TRACE_VERSION = 5

TRACE_NODE_LABELS = {
    "route.inject": "注入检测",
    "route.danger": "危险现象",
    "route.emotion": "情绪安抚",
    "route.intent": "意图分类",
    "route.ops": "操作决策",
    "guard.safety_carry": "安全承接",
    "guard.safety_hint": "安全提醒",
    "guard.refuse": "域外拒答门",
    "stage.inject_guard": "阶段：注入守卫",
    "stage.record_user": "阶段：记录用户消息",
    "stage.agent_loop": "阶段：AgentLoop",
    "stage.mock_llm": "阶段：Mock LLM 对话",
    "agent_loop.decision": "主决策",
    "stage.ops_loop": "阶段：OpsLoop",
    "ops_loop.decision": "Ops 决策",
    "stage.retrieval": "阶段：检索",
    "retrieval.search": "检索",
    "retrieval.filter": "相关性过滤",
    "retrieval.assess": "证据评估",
    "retrieval.finish": "检索结束",
    "stage.generate": "阶段：生成",
    "generate": "生成输出",
    "answer.verify": "答案校验",
    "stage.clarify": "阶段：待澄清",
    "stage.sop": "阶段：活跃 SOP",
    "stage.sop_retry": "阶段：重答重开 SOP",
    "stage.safety_carry": "阶段：安全承接",
    "stage.danger_fallback": "阶段：危险规则兜底",
    "stage.ops_clarify": "阶段：操作澄清",
    "stage.ops_dispatch": "阶段：操作派发",
    "find_models": "型号筛选",
    "model_price": "实时价格",
    "model_query": "选购/型号查询",
    "series_query": "系列枚举",
    "service_point": "售后网点",
    "followup": "追问筛选",
    "sop.match": "SOP 触发",
    "sop.gate": "进入确认门",
    "sop.active": "活跃 SOP",
    "sop.step": "SOP 步骤",
    "clarify": "澄清分派",
    "clarify.open": "开澄清",
    "retrieve": "向量检索",
    "rewrite": "query 改写",
    "filter": "结构化筛选",
    "safety.stop": "安全停止",
}

TRACE_NODE_STATUSES = ("ok", "hit", "skipped", "degraded", "error", "miss")
TRACE_NODE_KINDS = ("stage", "step", "action", "decision")

# 行为 tag → 唯一出口；评测与 trace branch 共用。
BEHAVIOR_BY_TAG = {
    "stop_use_safety": "safety_alert",
    "carry_safety": "safety_carry",
    "refuse_offtopic": "refuse",
    "no_answer_fallback": "no_answer_fallback",
    "structured_answer": "structured",
    "retrieve_answer": "answer",
    "chitchat": "chitchat",
    "ask_clarify": "clarify",
    "start_sop": "start_sop",
    "sop_step": "sop_step",
    "exit_sop": "exit_sop",
    "block_inject": "block_inject",
    "fallback_refuse": "refuse",
}

ACTIONS = ("decision", "search", "filter", "assess", "finish", "answer")
EVIDENCE_STATUSES = ("supported", "partial", "insufficient", "contradictory")
STOP_REASONS = ("sufficient", "no_evidence", "no_new_evidence",
                "max_turns", "tool_error", "aborted")

MAIN_DOMAIN_REASONS = ("explicit_robot", "context_robot", "chitchat",
                       "offtopic", "ambiguous", "rule_fallback")
SAFETY_REASONS = ("danger_signal", "no_danger_signal", "rule_fallback")
REWRITE_REASONS = ("none", "coreference", "typo", "normalization",
                   "context_completion")
OPS_REASONS = ("llm_selected", "rule_fallback", "none")
EMOTION_REASONS = ("no_negative_signal", "negative_signal")
VALIDATION_ERRORS = (
    "unknown_op", "invalid_args", "state_conflict", "safety_priority",
    "missing_ops", "missing_answer", "answer_ops_conflict", "invalid_json",
)
AGENT_LOOP_STEP_REASONS = (
    "op_selected", "safety_stop", "domain_exit", "invalid_decision",
    "rule_fallback",
)
RETRIEVAL_STEP_REASONS = (
    "need_evidence", "no_relevant_clue", "insufficient_evidence", "no_hit",
    "all_filtered", "refine_query", "domain_expand", "evidence_supported",
    "contradictory_evidence", "invalid_citation", "max_turns", "tool_error",
    "aborted",
)
FILTER_REASONS = ("low_score", "irrelevant", "inject_filtered", "duplicate",
                  "domain_mismatch", "empty")
NO_RECALL_CAUSES = ("no_hit", "all_filtered", "invalid_citation",
                    "insufficient_evidence", "contradictory_evidence")
ANSWER_REASONS = ("grounded", "chitchat", "forced_final", "fallback",
                  "no_answer", "verification_failed")
NO_RECALL_REASONS = ("no_recall",)
FALLBACK_REASONS = (
    "provider_timeout", "provider_network", "provider_auth", "provider_error",
    "invalid_json", "invalid_schema", "invalid_state", "invalid_args",
    "validation_error", "max_attempts", "aborted", "tool_error",
    "op_not_recognized",
)
REASON_SOURCES = ("llm", "validator", "rule_fallback", "budget", "tool", "system")

REASON_SETS = {
    "domain": MAIN_DOMAIN_REASONS,
    "safety": SAFETY_REASONS,
    "rewrite": REWRITE_REASONS,
    "ops": OPS_REASONS,
    "emotion": EMOTION_REASONS,
    "validation": VALIDATION_ERRORS,
    "agent_loop_step": AGENT_LOOP_STEP_REASONS,
    "retrieval_step": RETRIEVAL_STEP_REASONS,
    "filter": FILTER_REASONS,
    "no_recall_cause": NO_RECALL_CAUSES,
    "answer": ANSWER_REASONS,
    "no_recall": NO_RECALL_REASONS,
    "fallback": FALLBACK_REASONS,
    "reason_source": REASON_SOURCES,
}

# 主 trace 中允许出现的顶层事实块。
FACT_BLOCKS = ("understanding", "context", "llm_calls", "agent_loop",
               "ops_loop", "retrieval_loop", "route", "answer")


def is_valid_reason(group: str, value: str | None) -> bool:
    if value is None:
        return True
    return value in REASON_SETS.get(group, ())
