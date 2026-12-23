"""Stage 契约、执行器、迁移开关与确定性守卫。"""
from stages.agent_loop import AgentLoopStage
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from stages.generation import GenerationStage
from stages.guards import (
    ActiveSopGuard,
    InjectGuard,
    PendingClarifyGuard,
    RecordUserGuard,
    SopRetryGuard,
)
from stages.legacy import LegacyGateAdapter, NullLegacyGateAdapter
from stages.mock_llm import MockLLMStage
from stages.ops_dispatch import OpsDispatchStage
from stages.migration import (
    LEGACY_STAGE_DECISIONS,
    MIGRATION_ACTIONS,
    MIGRATION_MODES,
    MigrationDecision,
    MigrationPolicy,
    migration_decision,
)
from stages.runner import StageRunner, StageSpec
from stages.safety import (
    SafetyConfig,
    SafetyDecision,
    SafetyGuards,
    detect_danger,
    recent_carry_count,
    window_danger_word,
)

__all__ = [
    "Continue", "Finish", "Handoff", "StageOutcome",
    "StageSpec", "StageRunner",
    "MigrationDecision", "MigrationPolicy", "LEGACY_STAGE_DECISIONS",
    "MIGRATION_ACTIONS", "MIGRATION_MODES", "migration_decision",
    "LegacyGateAdapter", "NullLegacyGateAdapter", "MockLLMStage",
    "AgentLoopStage", "OpsDispatchStage", "GenerationStage",
    "InjectGuard", "RecordUserGuard", "PendingClarifyGuard",
    "ActiveSopGuard", "SopRetryGuard",
    "SafetyConfig", "SafetyDecision", "SafetyGuards",
    "detect_danger", "recent_carry_count", "window_danger_word",
]
