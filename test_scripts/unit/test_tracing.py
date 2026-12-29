"""Tracer 窄接口与显式 turn 绑定契约。"""
import os
import sys
import threading

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *
from mapper import trace_store
from mapper.trace import write
from mapper.tracing import ensure_tracer
from utils.tracing import NOOP_TRACER


def _reset(sid):
    try:
        reset_trace(sid)
    except Exception:
        pass


def test_bound_tracer_writes_bound_turn_from_other_thread():
    sid = "tracetest-bound-tracer"
    _reset(sid)
    trace_store.begin_turn(sid, "绑定 turn")
    turn = write._local.turn
    tracer = trace_store.bind_tracer(turn=turn)

    def worker():
        tracer.node("find_models", status="hit", in_={"from": "thread"},
                    out={"n": 1})
        tracer.add_ms("retrieve", 0.0)
        tracer.route("ops", state="win", winner="model")
        tracer.step("sop", id="repair")
        tracer.record_retrieval({"source": "bound"})
        tracer.record_chunks([("doc", 0.5, {})])
        tracer.behavior("structured_answer", {"kind": "thread"})

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    trace_store.end_turn()
    rec = read_last_turn(sid)
    nodes = [n for n in (rec.get("path") or []) if n.get("node") == "find_models"]
    _assert_eq(len(nodes), 1, "BoundTracer 写入绑定的 turn")
    _assert_eq((rec.get("route") or {}).get("ops", {}).get("state"), "win",
               "route 写入绑定 turn")
    _assert_eq((rec.get("retrieval") or {}).get("source"), "bound",
               "retrieval 写入绑定 turn")
    _assert_eq((rec.get("sop") or {}).get("id"), "repair",
               "step 写入绑定 turn")
    _assert_eq(rec.get("tag"), "structured_answer", "behavior 写入绑定 turn")
    _assert_true(isinstance(tracer, trace_store.BoundTracer), "返回 BoundTracer")
    _assert_true(isinstance(NOOP_TRACER, object), "NoopTracer 可用")
    _assert_true(ensure_tracer(None) is not None, "ensure_tracer 返回可用 tracer")


TESTS = [test_bound_tracer_writes_bound_turn_from_other_thread]


def run():
    reset()
    return run_tests("Tracer 契约测试", TESTS)


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
