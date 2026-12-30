"""Trace v5 文本报告，用于人工核对和调试。"""
from __future__ import annotations

import argparse

from trace import read


def render_turn(turn: dict) -> str:
    lines = []
    lines.append("turn %s | v%s | %s | %s" % (
        turn.get("trace_index", turn.get("turn_index")), turn.get("v"),
        turn.get("ts"), turn.get("session_id")))
    lines.append("query: %s" % (turn.get("query") or ""))
    if turn.get("branch"):
        lines.append("branch: %s | tag: %s" % (turn.get("branch"), turn.get("tag")))
    if turn.get("error"):
        lines.append("error: %s" % turn.get("error"))
    if turn.get("understanding"):
        lines.append("understanding: %s" % _compact(turn["understanding"]))
    ctx_block = turn.get("context")
    if isinstance(ctx_block, list) and ctx_block:
        lines.append("context: %d calls" % len(ctx_block))
        for item in ctx_block:
            stage = item.get("stage") or "-"
            attempt = item.get("attempt")
            label = "%s/%s" % (stage, attempt) if attempt is not None else str(stage)
            op = (" op=%s" % item.get("op")) if item.get("op") else ""
            lines.append(
                "  #%s %s%s history=%s msgs=%s tokens=%s truncated=%s" % (
                    item.get("call"), label, op,
                    item.get("history_msgs"), item.get("msgs"),
                    item.get("est_tokens"), item.get("truncated")))
    elif isinstance(ctx_block, dict) and ctx_block:
        lines.append("context: %s" % _compact(ctx_block))
    if turn.get("route"):
        lines.append("route: %s" % _compact(turn["route"]))
    calls = turn.get("llm_calls") or []
    if calls:
        lines.append("llm_calls: %d" % len(calls))
        for call in calls:
            stage = call.get("stage")
            phase = call.get("phase")
            label = "%s/%s" % (stage, phase) if phase else str(stage)
            lines.append("  #%s %s %s %sms model=%s" % (
                call.get("call"), label,
                call.get("status"), call.get("ms"), call.get("model")))
    if turn.get("decision_loop"):
        al = turn["decision_loop"]
        lines.append("decision_loop: attempts=%s/%s stop=%s state=%s" % (
            al.get("attempts"), al.get("max_attempts"),
            al.get("stop_reason"), al.get("state")))
        if al.get("refuse_reason"):
            lines.append("refuse: reason=%s fallback=%s" % (
                al.get("refuse_reason"), al.get("fallback")))
        for item in al.get("attempt_log") or []:
            lines.append("  #%s %s validation=%s errors=%s" % (
                item.get("attempt"), item.get("status"),
                item.get("decision_state"),
                ",".join(str(e) for e in (item.get("errors") or []))))
    if turn.get("ops_loop"):
        ol = turn["ops_loop"]
        lines.append("ops_loop: op=%s attempts=%s/%s stop=%s state=%s" % (
            ol.get("op"), ol.get("attempts"), ol.get("max_turns"),
            ol.get("stop_reason"), ol.get("state")))
        if ol.get("refuse_reason"):
            lines.append("ops_refuse: reason=%s fallback=%s" % (
                ol.get("refuse_reason"), ol.get("fallback")))
        for item in ol.get("attempt_log") or []:
            lines.append("  #%s %s errors=%s" % (
                item.get("attempt"), item.get("status"),
                ",".join(str(e) for e in (item.get("errors") or []))))
    ret = turn.get("retrieval") or {}
    if ret:
        ev = (ret.get("evidence") or {}).get("file")
        lines.append("retrieval: steps=%s%s" % (
            ret.get("steps") or len(ret.get("rounds") or []),
            (" evidence=%s" % ev) if ev else ""))
        for item in ret.get("rounds") or []:
            lines.append(
                "  #%s query=%s domain=%s kept=%s/%s full_kb=%s score=%s%s" % (
                    item.get("step"),
                    _compact(item.get("query") or ""),
                    item.get("domain") or "-",
                    item.get("n_kept", 0),
                    item.get("n_candidates", 0),
                    item.get("full_kb"),
                    item.get("score_kind") or "-",
                    (" err=%s" % item.get("error")) if item.get("error") else "",
                ))
    if turn.get("answer"):
        lines.append("answer: %s" % _compact(turn["answer"]))
    path = turn.get("path") or []
    if path:
        lines.append("path: %d nodes" % len(path))
        for item in path:
            by = (" by=%s" % item.get("by")) if item.get("by") else ""
            lines.append("  #%s parent=%s %s [%s/%s]%s" % (
                item.get("id"), item.get("parent"), item.get("node"),
                item.get("kind"), item.get("status"), by))
    return "\n".join(lines)


def _compact(obj) -> str:
    if isinstance(obj, dict):
        return " ".join("%s=%s" % (k, _compact(v)) for k, v in list(obj.items())[:8]
                        if v not in (None, "", [], {}))
    if isinstance(obj, (list, tuple)):
        return "[%s]" % ", ".join(_compact(v) for v in list(obj)[:6])
    text = str(obj)
    return text if len(text) <= 80 else text[:80] + "…"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="trace.report")
    parser.add_argument("--session", required=True)
    parser.add_argument("--date", default="")
    parser.add_argument("--turn", type=int)
    parser.add_argument("--chunks", action="store_true")
    args = parser.parse_args(argv)
    if args.chunks:
        rows = read.read_chunks(args.session, date=args.date, turn_index=args.turn)
        for row in rows:
            print("step=%s query=%s full_kb=%s n_chunks=%s" % (
                row.get("step"), row.get("query"), row.get("full_kb"),
                row.get("n_chunks")))
            for chunk in row.get("chunks") or []:
                print("  %s kept=%s reason=%s score=%s" % (
                    chunk.get("cid"), chunk.get("kept"),
                    chunk.get("filter_reason"), chunk.get("score")))
        return 0
    if args.date and args.turn is not None:
        turn = read.read_turn(args.session, args.date, args.turn)
    else:
        latest = read.latest_turn(args.session)
        turn = (read.read_turn(args.session, latest["date"], latest["turn_index"])
                if latest else {})
    if not turn:
        print("trace not found")
        return 1
    print(render_turn(turn))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
