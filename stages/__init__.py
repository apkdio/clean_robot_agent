"""Loop 版本的 Stage 契约、执行器与确定性守卫。"""
from stages.decision_loop import DecisionLoopStage
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from stages.generation import GenerationStage
from stages.guards import InjectGuard, RecordUserGuard
from stages.ops_loop import OpsLoopStage
from stages.runner import StageRunner, StageSpec

__all__ = [
    "Continue", "Finish", "Handoff", "StageOutcome",
    "StageSpec", "StageRunner",
    "DecisionLoopStage", "OpsLoopStage", "GenerationStage",
    "InjectGuard", "RecordUserGuard",
]
