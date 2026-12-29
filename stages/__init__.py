"""Loop 版本的 Stage 契约、执行器与入口阶段。"""
from stages.decision_loop import DecisionLoopStage
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from stages.generation import GenerationStage
from stages.inject_guard import InjectGuard
from stages.ops_loop import OpsLoopStage
from stages.record_user import RecordUserGuard
from stages.runner import StageRunner, StageSpec, as_stage_spec

__all__ = [
    "Continue", "Finish", "Handoff", "StageOutcome",
    "StageSpec", "StageRunner", "as_stage_spec",
    "DecisionLoopStage", "OpsLoopStage", "GenerationStage",
    "InjectGuard", "RecordUserGuard",
]
