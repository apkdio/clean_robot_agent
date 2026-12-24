"""Loop 版本的 Stage 契约、执行器与确定性守卫。"""
from stages.agent_loop import AgentLoopStage
from stages.contracts import Continue, Finish, Handoff, StageOutcome
from stages.generation import GenerationStage
from stages.guards import InjectGuard, RecordUserGuard
from stages.ops_loop import OpsLoopStage
from stages.runner import StageRunner, StageSpec

__all__ = [
    "Continue", "Finish", "Handoff", "StageOutcome",
    "StageSpec", "StageRunner",
    "AgentLoopStage", "OpsLoopStage", "GenerationStage",
    "InjectGuard", "RecordUserGuard",
]
