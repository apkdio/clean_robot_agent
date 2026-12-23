"""Phase 3 旧 Stage 迁移清单与 feature flag；默认只标记，不删除旧入口。"""
from __future__ import annotations

from dataclasses import dataclass

from common.config import get_migration_config

MIGRATION_ACTIONS = ("keep", "replace", "delete", "merge", "fallback_only")
MIGRATION_MODES = ("legacy_only", "shadow", "new_only")


@dataclass(frozen=True)
class MigrationDecision:
    stage: str
    action: str
    target: str
    note: str

    def __post_init__(self):
        if self.action not in MIGRATION_ACTIONS:
            raise ValueError("未知迁移动作：%r" % self.action)


LEGACY_STAGE_DECISIONS = (
    MigrationDecision("normalize", "delete", "agent_loop",
                      "入口不做规则归一化；raw query 保留，改写由 AgentLoop 完成"),
    MigrationDecision("inject", "keep", "inject_guard",
                      "代码注入守卫保留"),
    MigrationDecision("danger", "delete", "safety_stop",
                      "正常路径由 LLM safety 判断；失败统一固定拒答并记录 refuse_reason，不接旧危险词 fallback"),
    MigrationDecision("record_user", "keep", "record_user",
                      "用户消息记录保留"),
    MigrationDecision("emotion", "delete", "agent_loop",
                      "改为 MainDecision.emotion → TurnContext.reply_policy"),
    MigrationDecision("clarify", "keep", "pending_clarify",
                      "统一澄清状态机不迁移逻辑，只接前置入口"),
    MigrationDecision("sop", "keep", "active_sop",
                      "活跃 SOP 状态机不迁移逻辑，只接前置入口"),
    MigrationDecision("sop_retry", "keep", "sop_retry",
                      "重答重开 SOP 语义保留"),
    MigrationDecision("intent", "fallback_only", "agent_loop",
                      "旧分类头只作 fallback/shadow"),
    MigrationDecision("safety_carry", "keep", "safety_carry",
                      "恢复为 AgentLoop 决策后的后置安全校验"),
    MigrationDecision("other_downgrade", "merge", "agent_loop",
                      "合并到 domain fallback 策略"),
    MigrationDecision("ops_decide", "replace", "agent_loop",
                      "替换为 AgentLoop MainDecision"),
    MigrationDecision("ops_clarify", "keep", "ops_clarify",
                      "保留现有操作澄清消费与兜底能力"),
    MigrationDecision("ops_dispatch", "keep", "ops_dispatch",
                      "保留派发，只接收校验后的 op/args"),
    MigrationDecision("intent_exit", "replace", "agent_loop",
                      "chitchat/refuse 出口移入 MainDecision 结果"),
    MigrationDecision("retrieve", "replace", "retrieval",
                      "替换为 Retrieval Stage；旧 hybrid retriever 只作为 search 服务"),
    MigrationDecision("generate", "replace", "generation",
                      "替换为 Generation Stage，继续保持 SSE 与 answer_checker"),
)
_BY_STAGE = {item.stage: item for item in LEGACY_STAGE_DECISIONS}


def migration_decision(stage: str) -> MigrationDecision:
    if stage not in _BY_STAGE:
        raise KeyError("未知旧 Stage：%r" % stage)
    return _BY_STAGE[stage]


@dataclass(frozen=True)
class MigrationPolicy:
    mode: str = "shadow"
    legacy_fallback: bool = True

    def __post_init__(self):
        if self.mode not in MIGRATION_MODES:
            raise ValueError("MigrationPolicy.mode 不在闭集内：%r" % self.mode)

    @classmethod
    def from_config(cls) -> "MigrationPolicy":
        cfg = get_migration_config()
        mode = str(cfg.get("mode") or "shadow")
        if mode not in MIGRATION_MODES:
            mode = "shadow"
        return cls(mode=mode, legacy_fallback=bool(cfg.get("legacy_fallback", True)))

    @property
    def legacy_allowed(self) -> bool:
        return self.legacy_fallback and self.mode in ("legacy_only", "shadow")

    @property
    def new_path_allowed(self) -> bool:
        return self.mode in ("shadow", "new_only")

    def decision(self, stage: str) -> MigrationDecision:
        return migration_decision(stage)

    def legacy_enabled_for(self, stage: str) -> bool:
        decision = migration_decision(stage)
        return self.legacy_allowed and decision.action in ("keep", "fallback_only", "merge")
