"""Trace v5 写入：稳定核、事实块、path span、events/chunks 旁路。"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from common.logging import get_logger
from common.time_utils import now_iso
from common.tracing import NOOP_TRACER, Tracer
from trace import facts as fact_utils
from trace import paths, sidecar
from trace.schema import (
    DECISION_LOOP_ATTEMPT_STATUSES,
    DECISION_LOOP_STATES,
    BEHAVIOR_TAGS,
    BRANCHES,
    OPS_LOOP_ATTEMPT_STATUSES,
    OPS_LOOP_STATES,
    OPS_LOOP_STOP_REASONS,
    ROUTE_OPS_OUTCOMES,
    TRACE_NODE_KINDS,
    TRACE_NODE_LABELS,
    TRACE_NODE_STATUSES,
    TRACE_VERSION,
)

logger = get_logger("trace.store")

_local = threading.local()
_t0 = threading.local()
_lock = threading.RLock()
_SEQ: dict[tuple[str, str], int] = {}


def _now_iso() -> str:
    return now_iso()


def _iter_records(path: str):
    if not os.path.isfile(path):
        return
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    yield rec
    except OSError:
        return


def _next_trace_index(session_id: str) -> int:
    key = (paths.root_dir(), session_id)
    trace_file = paths.path(session_id)
    max_index = 0
    for rec in _iter_records(trace_file):
        val = rec.get("trace_index")
        if isinstance(val, int) and not isinstance(val, bool):
            max_index = max(max_index, val)
    seq = max(int(_SEQ.get(key, 0)), max_index) + 1
    _SEQ[key] = seq
    return seq


def reset_session_seq(session_id: str) -> None:
    """线程安全地清掉指定会话的内存序号缓存（供评测 reset_session 使用）。"""
    sid = str(session_id or "")
    if not sid:
        return
    with _lock:
        for key in [k for k in list(_SEQ) if k[1] == sid]:
            _SEQ.pop(key, None)


def event_turn() -> dict | None:
    """公开读取当前线程关联的事件 turn（含刚 end_turn 的收尾上下文）。"""
    return getattr(_local, "turn", None) or getattr(_local, "event_turn", None)


def event(event_name: str, **facts) -> None:
    """往当前线程关联的 turn 写入一条旁路事件（无活跃 turn 时静默跳过）。"""
    turn = event_turn()
    if turn:
        sidecar.event(event_name, turn=turn, **facts)


def begin_turn(session_id: str, query: str, retry: bool | None = None,
               trace_index: int | None = None,
               context_turn_index: int | None = None,
               turn_index: int | None = None) -> dict:
    """开一轮 trace；同一线程只保留当前轮。

    trace_index 会话内单调递增（重答不复用）；context_turn_index 为对应的 context 轮次。
    """
    end_turn()
    trace_file = paths.trace_file_id(session_id)
    day8 = trace_file.split("/")[0] if trace_file else ""
    seq_key = (paths.root_dir(), session_id)
    with _lock:
        explicit = trace_index if trace_index is not None else turn_index
        index = explicit if explicit is not None else _next_trace_index(session_id)
        _SEQ[seq_key] = max(int(_SEQ.get(seq_key, 0)), int(index))
    if retry is None:
        try:
            from trace.read import latest_turn
            retry = bool((latest_turn(session_id) or {}).get("query") == query)
        except Exception:  # noqa: BLE001
            retry = False
    ctx_index = (int(context_turn_index)
                 if context_turn_index is not None else int(index))
    turn = {
        "v": TRACE_VERSION,
        "ts": _now_iso(),
        "session_id": session_id,
        "trace_index": index,
        "context_turn_index": ctx_index,
        "trace_file": trace_file,
        "query": query,
        "retry": bool(retry),
        "tag": None,
        "tags": [],
        "detail": {},
        "route": {},
        "branch": None,
        "path": [],
        "retrieval": {},
        "answer": {},
        "understanding": {},
        "context": [],
        "llm_calls": [],
        "decision_loop": {},
        "ops_loop": {},
        "span_seq": 0,
        "span_stack": [],
        "_day": day8,
        "ms": {},
        "aborted": False,
        "error": None,
    }
    _local.turn = turn
    _local.event_turn = turn
    _t0.started = time.perf_counter()
    sidecar.event("begin", turn=turn, query=str(query or "")[:200],
                  retry=bool(retry))
    return turn


def _require_turn() -> dict | None:
    return getattr(_local, "turn", None)


def _next_span_id(turn: dict) -> int:
    turn["span_seq"] = int(turn.get("span_seq") or 0) + 1
    return turn["span_seq"]


def _parent(turn: dict):
    stack = turn.get("span_stack") or []
    return stack[-1] if stack else None


def begin_span(name: str, kind: str = "step", parent: int | None = None,
               in_: dict | None = None) -> int | None:
    turn = _require_turn()
    if not turn:
        return None
    if name not in TRACE_NODE_LABELS:
        raise ValueError("未登记的 trace 节点：%s" % name)
    if kind not in TRACE_NODE_KINDS:
        raise ValueError("未知 span kind：%s" % kind)
    parent = _parent(turn) if parent is None else parent
    span_id = _next_span_id(turn)
    rec = {"id": span_id, "parent": parent, "node": name,
           "kind": kind, "status": "running"}
    in_facts = fact_utils.to_facts(in_ or {})
    if in_facts:
        rec["in"] = in_facts
    turn["path"].append(rec)
    turn["span_stack"].append(span_id)
    sidecar.event("span.begin", turn=turn, id=span_id, parent=parent,
                  name=name, kind=kind, facts=in_facts)
    return span_id


def end_span(span_id: int | None, status: str = "ok", by: str | None = None,
             out: dict | None = None, ms: int | None = None) -> None:
    turn = _require_turn()
    if not turn or span_id is None:
        return
    if status not in TRACE_NODE_STATUSES:
        raise ValueError("未知 span status：%s" % status)
    rec = next((n for n in turn["path"] if n.get("id") == span_id), None)
    if rec is None:
        return
    rec["status"] = status
    if by:
        rec["by"] = by
    out_facts = fact_utils.to_facts(out or {})
    if out_facts:
        rec["out"] = out_facts
    if ms is not None:
        rec["ms"] = int(ms)
    stack = turn.get("span_stack") or []
    if span_id in stack:
        stack[:] = stack[: stack.index(span_id)]
    sidecar.event("span.end", turn=turn, id=span_id, status=status, by=by,
                  ms=rec.get("ms"), facts=out_facts)


def node(name: str, status: str = "ok", by: str | None = None,
         in_: dict | None = None, out: dict | None = None,
         kind: str = "step", *, parent: int | None = None,
         turn: dict | None = None) -> None:
    active_turn = turn if turn is not None else _require_turn()
    if not active_turn:
        return
    if name not in TRACE_NODE_LABELS:
        raise ValueError("未登记的 trace 节点：%s" % name)
    if status not in TRACE_NODE_STATUSES:
        raise ValueError("未知节点 status：%s" % status)
    if kind not in TRACE_NODE_KINDS:
        raise ValueError("未知节点 kind：%s" % kind)
    in_facts = fact_utils.to_facts(in_ or {})
    out_facts = fact_utils.to_facts(out or {})
    with _lock:
        resolved_parent = _parent(active_turn) if parent is None else parent
        rec = {"id": _next_span_id(active_turn), "parent": resolved_parent,
               "node": name, "kind": kind, "status": status}
        if by:
            rec["by"] = by
        if in_facts:
            rec["in"] = in_facts
        if out_facts:
            rec["out"] = out_facts
        if name in active_turn["ms"]:
            rec["ms"] = active_turn["ms"][name]
        active_turn["path"].append(rec)
    sidecar.event("node", turn=active_turn, id=rec["id"], parent=rec["parent"],
                  name=name, kind=kind, status=status, by=by,
                  facts={**in_facts, **out_facts})


def route(name: str, **facts) -> None:
    turn = _require_turn()
    if not turn:
        return
    data = fact_utils.to_facts(facts)
    turn["route"].setdefault(name, {}).update(data)
    sidecar.event("route", turn=turn, name=name, facts=data)


def route_ops(data: dict) -> None:
    turn = _require_turn()
    if not turn:
        return
    payload = dict(data or {})
    outcome = payload.get("outcome")
    if outcome is not None and outcome not in ROUTE_OPS_OUTCOMES:
        raise ValueError("未登记的 route.ops.outcome：%s" % outcome)
    turn["route"]["ops"] = fact_utils.trim(payload)
    sidecar.event("route_ops", turn=turn, facts=fact_utils.to_facts(payload))


def record_context(data: dict) -> None:
    """在每次正式发给 LLM 前追加一条 context 汇总；请求正文已落在 llm_raw。"""
    turn = _require_turn()
    if not turn:
        return
    clean = fact_utils.to_facts(data or {})
    if not clean:
        return
    if not isinstance(turn.get("context"), list):
        turn["context"] = []
    clean["call"] = len(turn["context"]) + 1
    turn["context"].append(clean)
    sidecar.event("context", turn=turn, **clean)


def set_understanding(data: dict) -> None:
    turn = _require_turn()
    if not turn:
        return
    turn["understanding"] = fact_utils.to_facts(data or {})
    sidecar.event("understanding", turn=turn, facts=turn["understanding"])


def llm_call(record: dict) -> None:
    turn = _require_turn()
    if not turn:
        return
    allowed = ("call", "stage", "phase", "provider", "model", "status", "ms",
               "max_turns", "max_search_turns", "search_turns", "tools",
               "stream", "degraded", "error", "usage")
    clean = {k: fact_utils.trim(v) for k, v in (record or {}).items() if k in allowed}
    # 同一轮里各 Stage 的调用统一按顺序编号，避免 decision_loop / ops_loop 都出现 call=1。
    clean["call"] = len(turn["llm_calls"]) + 1
    turn["llm_calls"].append(clean)
    sidecar.event("llm_call", turn=turn,
                  **{k: v for k, v in clean.items() if k != "usage"})


def decision_loop(data: dict) -> None:
    turn = _require_turn()
    if not turn:
        return
    payload = dict(data or {})
    state = payload.get("state")
    if state is not None and state not in DECISION_LOOP_STATES:
        raise ValueError("未登记的 decision_loop.state：%s" % state)
    for item in payload.get("attempt_log") or []:
        status = item.get("status") if isinstance(item, dict) else None
        if status is not None and status not in DECISION_LOOP_ATTEMPT_STATUSES:
            raise ValueError("未登记的 decision_loop attempt.status：%s" % status)
    turn["decision_loop"] = fact_utils.trim(payload)
    sidecar.event("decision_loop", turn=turn, **fact_utils.to_facts(payload))


def ops_loop(data: dict) -> None:
    turn = _require_turn()
    if not turn:
        return
    payload = dict(data or {})
    state = payload.get("state")
    if state is not None and state not in OPS_LOOP_STATES:
        raise ValueError("未登记的 ops_loop.state：%s" % state)
    stop_reason = payload.get("stop_reason")
    if stop_reason is not None and stop_reason not in OPS_LOOP_STOP_REASONS:
        raise ValueError("未登记的 ops_loop.stop_reason：%s" % stop_reason)
    for item in payload.get("attempt_log") or []:
        status = item.get("status") if isinstance(item, dict) else None
        if status is not None and status not in OPS_LOOP_ATTEMPT_STATUSES:
            raise ValueError("未登记的 ops_loop attempt.status：%s" % status)
    turn["ops_loop"] = fact_utils.trim(payload)
    sidecar.event("ops_loop", turn=turn, **fact_utils.to_facts(payload))


def answer(**facts) -> None:
    turn = _require_turn()
    if not turn:
        return
    turn["answer"].update(fact_utils.to_facts(facts))
    sidecar.event("answer", turn=turn, facts=fact_utils.to_facts(facts))


def note_behavior(tag: str, detail: dict | None = None) -> None:
    """记录过程行为事件；只写 tags/tag，不推导最终 branch。"""
    turn = _require_turn()
    if not turn:
        return
    if tag not in BEHAVIOR_TAGS:
        raise ValueError("未登记的 behavior tag：%s" % tag)
    turn["tag"] = tag
    turn["tags"].append(tag)
    if detail:
        turn["detail"].update(fact_utils.to_facts(detail))
    sidecar.event("behavior", turn=turn, tag=tag,
                  facts=fact_utils.to_facts(detail or {}))


def set_branch(branch: str) -> None:
    """显式设置一轮的最终出口；必须属于 BRANCHES 闭集。"""
    turn = _require_turn()
    if not turn:
        return
    if branch not in BRANCHES:
        raise ValueError("未登记的 branch：%s" % branch)
    turn["branch"] = branch
    sidecar.event("branch", turn=turn, branch=branch)


def set_outcome(branch: str, *, tag: str | None = None,
                detail: dict | None = None) -> None:
    """设置最终出口，并可选记录主行为 tag 与事实。"""
    if branch not in BRANCHES:
        raise ValueError("未登记的 branch：%s" % branch)
    set_branch(branch)
    if tag is not None:
        note_behavior(tag, detail)
    elif detail:
        turn = _require_turn()
        if turn:
            turn["detail"].update(fact_utils.to_facts(detail))
            sidecar.event("behavior", turn=turn, tag=None,
                          facts=fact_utils.to_facts(detail))


def note_error(error: BaseException | str) -> None:
    turn = _require_turn()
    if not turn:
        return
    if isinstance(error, BaseException):
        text = "%s: %s" % (type(error).__name__, error)
    else:
        text = str(error)
    turn["error"] = text[:300]
    sidecar.event("error", turn=turn, message=turn["error"])


def add_ms(name: str, started_at: float, *,
           turn: dict | None = None) -> None:
    active_turn = turn if turn is not None else _require_turn()
    if not active_turn:
        return
    spent = int((time.perf_counter() - started_at) * 1000)
    with _lock:
        active_turn["ms"][name] = spent
    sidecar.event("ms", turn=active_turn, name=name, ms=spent)


def _normalize_chunk(item, step: int, rank: int) -> dict:
    if hasattr(item, "to_sidecar"):
        item = item.to_sidecar()
    if not isinstance(item, dict):
        item = {"text": str(item)}
    text = str(item.get("text") or item.get("page_content") or "")
    out = {
        "cid": str(item.get("cid") or f"s{step}-r{rank}"),
        "rank": int(item.get("rank") or rank),
        "file": item.get("file") or item.get("file_name"),
        "entry": str(item.get("entry") or "")[:80],
        "score": item.get("score"),
        "kept": bool(item.get("kept", True)),
        "filter_reason": item.get("filter_reason"),
        "text": text if len(text) <= sidecar.CHUNK_MAX_CHARS
        else text[: sidecar.CHUNK_MAX_CHARS] + "…",
    }
    for key in ("metadata", "rerank", "rrf", "dense_rank", "sparse_rank"):
        if key in item:
            out[key] = fact_utils.trim(item[key])
    return out


def record_retrieval(data: dict, *, upsert_step: int | None = None,
                     turn: dict | None = None) -> None:
    """追加单轮检索汇总到主 trace retrieval.rounds；明细留在旁路 chunks。"""
    active_turn = turn if turn is not None else _require_turn()
    if not active_turn:
        return
    clean = fact_utils.to_facts(data or {})
    if not clean:
        return
    with _lock:
        ret = active_turn.setdefault("retrieval", {})
        rounds = ret.setdefault("rounds", [])
        changed = True
        if upsert_step is not None:
            target = int(upsert_step)
            for idx in range(len(rounds) - 1, -1, -1):
                if rounds[idx].get("step") == target:
                    changed = rounds[idx] != clean
                    rounds[idx] = clean
                    break
            else:
                rounds.append(clean)
        else:
            rounds.append(clean)
        ret["steps"] = max(int(ret.get("steps") or 0), len(rounds))
    if changed:
        sidecar.event("retrieval", turn=active_turn, facts=clean)


def record_chunks(step: int, phase: str = "retrieval", query: str = "",
                  domain: str | None = None, tool: str = "search",
                  candidates: list | None = None,
                  full_kb: bool = False, *,
                  turn: dict | None = None) -> dict:
    """每次检索追加一条 chunks 旁路记录；丢弃候选也保留。"""
    active_turn = turn if turn is not None else _require_turn()
    chunks = [_normalize_chunk(item, step, rank)
              for rank, item in enumerate(candidates or [], 1)]
    record = {
        "v": sidecar.SIDE_VERSION,
        "ts": _now_iso(),
        "session_id": active_turn.get("session_id") if active_turn else "",
        "trace_index": active_turn.get("trace_index") if active_turn else None,
        "trace_file": active_turn.get("trace_file") if active_turn else "",
        "step": int(step),
        "phase": phase,
        "tool": tool,
        "query": query,
        "domain": domain,
        "full_kb": bool(full_kb),
        "n_chunks": sum(1 for c in chunks if c["kept"]),
        "chunks": chunks,
    }
    if active_turn:
        record["_day"] = active_turn.get("_day") or ""
        path = sidecar.append_chunk_record(record)
        record.pop("_day", None)
        with _lock:
            active_turn["retrieval"]["evidence"] = {"file": os.path.basename(path)}
            active_turn["retrieval"]["steps"] = int(
                active_turn["retrieval"].get("steps") or 0) + 1
        sidecar.event("chunks", turn=active_turn, step=int(step),
                      n_chunks=record["n_chunks"])
    return record


def events_of(session_id: str, day: str = "") -> list[dict]:
    return sidecar.events_of(session_id, day=day)


def turn_anchor() -> dict:
    turn = _require_turn() or {}
    if turn.get("trace_index") is None:
        return {}
    return {"trace_file": turn.get("trace_file") or "",
            "trace_index": turn.get("trace_index")}


def trace_indices_for_context(session_id: str, context_turn_index: int,
                              current_trace_index: int | None = None) -> list[int]:
    """该 context turn 关联的所有 trace_index（含历史重答/回滚尝试与当前尝试）。"""
    out: set[int] = set()
    if isinstance(current_trace_index, int) and not isinstance(current_trace_index, bool):
        out.add(current_trace_index)
    for rec in _iter_records(paths.path(session_id)):
        ti = rec.get("context_turn_index")
        idx = rec.get("trace_index")
        if (ti == context_turn_index
                and isinstance(idx, int) and not isinstance(idx, bool)):
            out.add(idx)
    return sorted(out)


def last_turn_meta(session_id: str = "") -> dict:
    """同一线程最近结束的一轮 trace 摘要，避免按 query 文本反查锚点。"""
    turn = getattr(_local, "event_turn", None) or getattr(_local, "turn", None)
    if not turn:
        return {}
    if session_id and turn.get("session_id") != session_id:
        return {}
    anchor = None
    if turn.get("trace_index") is not None:
        anchor = {"trace_file": turn.get("trace_file") or "",
                  "trace_index": turn.get("trace_index")}
    return {"branch": turn.get("branch") or "", "anchor": anchor}


def _finalize(turn: dict, reply: str) -> None:
    branch = turn.get("branch")
    if branch is not None and branch not in BRANCHES:
        raise ValueError("未登记的 branch：%s" % branch)
    ans = turn.get("answer") or {}
    if branch:
        if not ans.get("kind"):
            ans["kind"] = branch
        if ans.get("model") is None:
            ans["model"] = None
        if reply:
            ans["chars"] = len(reply)
            ans["delivered_chars"] = len(reply)
        else:
            ans.setdefault("chars", 0)
            ans.setdefault("delivered_chars", 0)
        turn["answer"] = ans


def end_turn(aborted: bool = False, reply: str = "") -> None:
    """收尾落盘；写入成功后清掉本轮 events，失败时保留旁路。"""
    turn = _require_turn()
    if not turn:
        return
    _local.turn = None
    _local.event_turn = turn
    try:
        turn["aborted"] = bool(aborted)
        started = getattr(_t0, "started", None)
        if started:
            turn["ms"]["total"] = int((time.perf_counter() - started) * 1000)
        _finalize(turn, reply)
        turn.pop("span_stack", None)
        day = turn.get("_day") or ""
        sidecar.event("end", turn=turn, aborted=bool(aborted),
                      branch=turn.get("branch"), tag=turn.get("tag"),
                      error=turn.get("error"))
        record = dict(turn)
        record.pop("_day", None)
        written = sidecar.append_jsonl(
            paths.path(turn.get("session_id"), day=day, create=True), record, durable=True)
        if written:
            sidecar.prune_turn_events(turn.get("session_id"), day,
                                      turn.get("trace_index"))
        turn.pop("_day", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[Trace] end_turn failed: %s", type(exc).__name__)


class TraceSink:
    """把 LoopProvider 的调用/步骤摘要接到当前 trace，不保存第二份 trace。"""

    def on_llm_call(self, record: dict) -> None:
        llm_call(record)

    def on_step(self, step_obj) -> None:
        payload = step_obj.to_dict() if hasattr(step_obj, "to_dict") else step_obj
        event("loop_step", payload=payload)


class BoundTracer:
    """绑定 turn 与父 span_id 的窄接口实现，可安全跨线程传递。"""

    def __init__(self, turn: dict, parent_span_id: int | None = None) -> None:
        self._turn = turn
        self._parent_span_id = parent_span_id

    def node(self, name: str, status: str = "ok", by: str | None = None,
             in_: dict | None = None, out: dict | None = None,
             kind: str = "step") -> None:
        node(name, status=status, by=by, in_=in_, out=out, kind=kind,
             parent=self._parent_span_id, turn=self._turn)

    def add_ms(self, name: str, started_at: float) -> None:
        add_ms(name, started_at, turn=self._turn)

    def record_retrieval(self, data: dict, *,
                         upsert_step: int | None = None) -> None:
        record_retrieval(data, upsert_step=upsert_step, turn=self._turn)

    def record_chunks(self, step: int, phase: str = "retrieval",
                      query: str = "", domain: str | None = None,
                      tool: str = "search", candidates: list | None = None,
                      full_kb: bool = False) -> dict:
        return record_chunks(
            step, phase=phase, query=query, domain=domain, tool=tool,
            candidates=candidates, full_kb=full_kb, turn=self._turn,
        )


class ActiveTurnTracer:
    """动态跟随当前线程活跃 turn；未开启 turn 时自动成为 no-op。"""

    def node(self, name: str, status: str = "ok", by: str | None = None,
             in_: dict | None = None, out: dict | None = None,
             kind: str = "step") -> None:
        node(name, status=status, by=by, in_=in_, out=out, kind=kind)

    def add_ms(self, name: str, started_at: float) -> None:
        add_ms(name, started_at)

    def record_retrieval(self, data: dict, *,
                         upsert_step: int | None = None) -> None:
        record_retrieval(data, upsert_step=upsert_step)

    def record_chunks(self, step: int, phase: str = "retrieval",
                      query: str = "", domain: str | None = None,
                      tool: str = "search", candidates: list | None = None,
                      full_kb: bool = False) -> dict:
        return record_chunks(
            step, phase=phase, query=query, domain=domain, tool=tool,
            candidates=candidates, full_kb=full_kb,
        )


_ACTIVE_TRACER = ActiveTurnTracer()


def active_tracer() -> Tracer:
    return _ACTIVE_TRACER


def bind_tracer(parent_span_id: int | None = None,
                turn: dict | None = None) -> Tracer:
    target = turn if turn is not None else _require_turn()
    if not target:
        return NOOP_TRACER
    resolved_parent = _parent(target) if parent_span_id is None else parent_span_id
    return BoundTracer(target, resolved_parent)
