"""主决策契约枚举：供 DecisionLoopStage 与 trace.schema 单向共用。"""
from __future__ import annotations

MAIN_DOMAIN_REASONS = (
    "explicit_robot",
    "context_robot",
    "chitchat",
    "offtopic",
    "ambiguous",
)
SAFETY_REASONS = ("danger_signal", "no_danger_signal")
REWRITE_REASONS = (
    "none",
    "coreference",
    "typo",
    "normalization",
    "context_completion",
)
OPS_REASONS = ("llm_selected", "none")
EMOTION_REASONS = ("no_negative_signal", "negative_signal")

__all__ = [
    "EMOTION_REASONS",
    "MAIN_DOMAIN_REASONS",
    "OPS_REASONS",
    "REWRITE_REASONS",
    "SAFETY_REASONS",
]
