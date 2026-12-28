"""Trace v5：稳定核、事实块、path span 与旁路证据。"""
from trace.read import find_turn, find_turn_by_index, latest_turn, read_chunks, read_turn, read_turns
from trace.schema import TRACE_VERSION
from trace.sidecar import CHUNK_KIND, EVENT_KIND, FEEDBACK_KIND, events_of
from trace.store import (
    TraceSink,
    add_ms,
    answer,
    begin_span,
    begin_turn,
    chunks,
    context,
    current_turn,
    decision_loop,
    end_span,
    end_turn,
    llm_call,
    node,
    note_behavior,
    note_error,
    ops_loop,
    record_chunks,
    record_context,
    record_retrieval,
    route,
    route_ops,
    set_answer,
    set_branch,
    set_context,
    set_outcome,
    set_understanding,
    turn_anchor,
    understanding,
)

__all__ = [
    "TRACE_VERSION", "CHUNK_KIND", "EVENT_KIND", "FEEDBACK_KIND", "TraceSink",
    "add_ms", "answer", "begin_span", "begin_turn", "chunks",
    "context", "current_turn", "decision_loop", "end_span", "end_turn", "events_of",
    "find_turn", "find_turn_by_index", "latest_turn", "llm_call",
    "node", "note_behavior", "note_error", "read_chunks", "read_turn",
    "ops_loop", "read_turns", "record_chunks", "record_context",
    "record_retrieval", "route", "route_ops",
    "set_answer", "set_branch", "set_context", "set_outcome",
    "set_understanding", "turn_anchor", "understanding",
]
