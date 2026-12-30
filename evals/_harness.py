"""AgentLoop 评测公共基础设施：路径注入、隔离目录、断言计数、数据集读取、trace 读取。

评测轨统一约定：
  - 每个轨暴露 `run() -> (passed, total, skipped)`，由 `evals.run_evals` 聚合；
  - 数据集放在 `data/eval/<track>/golden.jsonl`（本地，已 gitignore），
    基线/复核清单等运行产物放在 `data/eval/<track>/`（已 gitignore）；
  - 评测期间 trace / 会话写入 `data/eval/_runtime/`，不污染真实 `data/traces`、`data/context`。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

EVALS_DIR = PROJECT_ROOT / "evals"
# 评测集与基线都是本地数据（data/* 已 gitignore），与代码目录 evals/ 分离。
DATASETS_DIR = PROJECT_ROOT / "data" / "eval"
RUNTIME_DIR = DATASETS_DIR / "_runtime"

E2E = "--e2e" in sys.argv

_total = 0
_passed = 0
_skipped = 0
_failed: list[tuple[str, str]] = []


# ──────────────────────────────────────────────────────────────
# 计数与断言（对齐外层 test_scripts/_runner.py 的用法）
# ──────────────────────────────────────────────────────────────

def reset() -> None:
    global _total, _passed, _skipped
    _total = _passed = _skipped = 0
    _failed.clear()


def _record(name: str, ok: bool, detail: str = "") -> None:
    global _total, _passed
    _total += 1
    if ok:
        _passed += 1
    else:
        _failed.append((name, detail))


def _skip(reason: str = "需要 --e2e") -> None:
    global _skipped
    _skipped += 1
    print(f"  SKIP {reason}")


def _assert(cond: Any, msg: str = "") -> None:
    ok = bool(cond)
    _record(msg or "断言", ok)
    print(("  OK   " if ok else "  FAIL ") + msg)


def _assert_eq(actual: Any, expected: Any, msg: str = "") -> None:
    ok = actual == expected
    _record(msg or "相等断言", ok, f"期望={expected!r} 实际={actual!r}")
    print(("  OK   " if ok else "  FAIL ") + msg
          + ("" if ok else f"  [期望={expected!r} 实际={actual!r}]"))


def _assert_true(actual: Any, msg: str = "") -> None:
    ok = bool(actual)
    _record(msg or "真值断言", ok, f"实际={actual!r}")
    print(("  OK   " if ok else "  FAIL ") + msg
          + ("" if ok else f"  [实际={actual!r}]"))


def _assert_false(actual: Any, msg: str = "") -> None:
    ok = not actual
    _record(msg or "假值断言", ok, f"实际={actual!r}")
    print(("  OK   " if ok else "  FAIL ") + msg
          + ("" if ok else f"  [实际={actual!r}]"))


def _assert_in(content: Any, container: Any, msg: str = "") -> None:
    ok = content in container
    _record(msg or f"包含断言 {content!r}", ok, f"未找到 {content!r}")
    print(("  OK   " if ok else "  FAIL ") + msg
          + ("" if ok else f"  [未找到 {content!r}]"))


def _assert_not_in(content: Any, container: Any, msg: str = "") -> None:
    ok = content not in container
    _record(msg or f"不包含断言 {content!r}", ok, f"出现了 {content!r}")
    print(("  OK   " if ok else "  FAIL ") + msg
          + ("" if ok else f"  [出现了 {content!r}]"))


def _assert_raises(exc_type: type[BaseException], fn, msg: str = "") -> None:
    try:
        fn()
    except exc_type:
        _record(msg or f"应抛出 {exc_type.__name__}", True)
        print("  OK   " + msg)
    except Exception as exc:  # noqa: BLE001
        _record(msg or f"应抛出 {exc_type.__name__}", False,
                f"抛出了 {type(exc).__name__}: {exc}")
        print(f"  FAIL {msg}  [抛出 {type(exc).__name__}: {exc}]")
    else:
        _record(msg or f"应抛出 {exc_type.__name__}", False, "未抛出异常")
        print(f"  FAIL {msg}  [未抛出 {exc_type.__name__}]")


def stats() -> tuple[int, int, int]:
    return _passed, _total, _skipped


def arg_value(flag: str) -> str | None:
    if flag in sys.argv:
        index = sys.argv.index(flag)
        if index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return None


# ──────────────────────────────────────────────────────────────
# 隔离：评测写入 data/eval/_runtime，不碰真实 trace / 会话
# ──────────────────────────────────────────────────────────────

def ensure_isolation() -> dict:
    """设置评测隔离目录（幂等）；显式设置的环境变量优先，便于临时指向真实目录排查。"""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AGENTLOOP_TRACE_DIR", str(RUNTIME_DIR / "traces"))
    os.environ.setdefault("AGENTLOOP_CONTEXT_DIR", str(RUNTIME_DIR / "context"))
    return {
        "trace_dir": os.environ["AGENTLOOP_TRACE_DIR"],
        "context_dir": os.environ["AGENTLOOP_CONTEXT_DIR"],
    }


def reset_session(sid: str) -> None:
    """清掉一个评测会话的上下文与 trace 落盘，保证同一用例可重复运行。"""
    from context import store as session_store
    from trace import paths as trace_paths
    from trace import store as trace_store

    try:
        trace_store.end_turn()
    except Exception:  # noqa: BLE001
        pass
    try:
        session_store.delete_session(sid)
    except Exception:  # noqa: BLE001
        pass
    try:
        directory = trace_paths.session_dir(sid, create=False)
        if directory and os.path.isdir(directory):
            shutil.rmtree(directory, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        trace_store.reset_session_seq(sid)
    except Exception:  # noqa: BLE001
        pass


# ──────────────────────────────────────────────────────────────
# 数据集
# ──────────────────────────────────────────────────────────────

def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_pairs(pairs) -> str:
    text = "\n".join(f"{k}:{v}" for k, v in sorted(pairs))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def dataset_path(track: str) -> Path:
    return DATASETS_DIR / track / "golden.jsonl"


def load_jsonl(path: str | os.PathLike) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_dataset(path: str | os.PathLike) -> tuple[dict, list[dict]]:
    """读评测集：首行 `_meta` 作为元信息，其余每行一个场景。文件缺失返回 (None, [])。"""
    p = Path(path)
    if not p.is_file():
        return None, []
    rows = load_jsonl(p)
    meta = rows[0] if rows and isinstance(rows[0], dict) and rows[0].get("_meta") else {}
    cases = [r for r in rows if not (isinstance(r, dict) and r.get("_meta"))]
    return meta, cases


def evalset_meta(path: str | os.PathLike) -> dict:
    """评测集版本：文件 + 短哈希 + 条数 + 数据集 version（空行与 `_meta` 行不计）。"""
    p = Path(path)
    rel = os.path.relpath(p, PROJECT_ROOT).replace("\\", "/")
    if not p.is_file():
        return {"file": rel, "sha256": "missing", "cases": 0, "version": None}
    meta, cases = load_dataset(p)
    return {"file": rel, "sha256": file_sha256(p)[:8], "cases": len(cases),
            "version": meta.get("version")}


# ──────────────────────────────────────────────────────────────
# Workflow / trace 驱动
# ──────────────────────────────────────────────────────────────

def build_eval_stages(provider: Any, *, message_sink: Any = None,
                      ops_registry: Any = None,
                      summary_every_turns: int | None = None):
    """直接复用 workflow.default_stages，只把 GenerationStage 的节流关掉。

    summary_every_turns 不为 None 时替换 SummaryStage 的触发阈值（脚本化离线轨用它避免
    隐藏的摘要 LLM 调用打乱 scripts；摘要行为由契约轨单独验证）。
    """
    from workflow import default_stages

    stages = list(default_stages(
        message_sink=message_sink,
        provider=provider,
        ops_registry=ops_registry,
        chunk_delay_ms=0,
    ))
    if summary_every_turns is not None:
        from stages.summary import SummaryStage

        rebuilt = []
        for stage in stages:
            if getattr(stage, "stage_id", "") == "summary":
                rebuilt.append(SummaryStage(
                    provider=stage.provider,
                    history_source=stage.history_source,
                    budget=stage.budget,
                    every_turns=summary_every_turns,
                    max_chars=stage.max_chars,
                ))
            else:
                rebuilt.append(stage)
        stages = rebuilt
    return tuple(stages)


def run_workflow_turn(sid: str, query: str, *, provider: Any,
                      ops_registry: Any = None, message_sink: Any = None,
                      summary_every_turns: int | None = None):
    """跑一轮真实 Workflow，返回 (WorkflowResult, 本轮 trace 记录)。"""
    from workflow import Workflow

    workflow = Workflow(build_eval_stages(
        provider, message_sink=message_sink, ops_registry=ops_registry,
        summary_every_turns=summary_every_turns))
    result = workflow.run(sid, query)
    return result, last_trace_record(sid)


def last_trace_record(sid: str) -> dict:
    from trace import read

    latest = read.latest_turn(sid)
    if not latest:
        return {}
    return read.read_turn(sid, latest["date"], latest["turn_index"])


def trace_brief(record: dict) -> str:
    """把一条 trace 压成一行人读摘要，失败时附在断言信息里便于归因。"""
    if not record:
        return ""
    bits = []
    understanding = record.get("understanding") or {}
    if understanding.get("domain"):
        bits.append("domain=%s" % understanding["domain"])
    if understanding.get("ops"):
        bits.append("understanding.ops=%s" % understanding["ops"])
    route_ops = (record.get("route") or {}).get("ops") or {}
    if route_ops:
        bits.append("op=%s/outcome=%s/direct=%s" % (
            route_ops.get("op"), route_ops.get("outcome"),
            route_ops.get("direct_reply")))
    decision = record.get("decision_loop") or {}
    if decision:
        bits.append("decision=%s/%s/%s" % (
            decision.get("state"), decision.get("stop_reason"),
            [a.get("status") for a in (decision.get("attempt_log") or [])]))
    ops = record.get("ops_loop") or {}
    if ops:
        bits.append("ops_loop=%s/%s/%s" % (
            ops.get("state"), ops.get("stop_reason"),
            [a.get("status") for a in (ops.get("attempt_log") or [])]))
    if record.get("branch"):
        bits.append("branch=%s" % record["branch"])
    if record.get("refuse_reason"):
        bits.append("refuse=%s" % record["refuse_reason"])
    return " · ".join(bits)
