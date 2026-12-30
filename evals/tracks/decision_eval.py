"""轨道 2：确定性决策 / 工具循环轨（离线、无需 LLM 与 Ollama）。

DecisionLoop 的「脑子」是模型，但模型之外的编排必须可确定性地验证：
用脚本化 LLM 输出（MockLLMClient）驱动真实 Workflow（注入守卫 → DecisionLoop → OpsLoop → Generation），
工具执行器除 knowledge_search 用确定性检索桩外全部走真实实现（find_models / service_point）。
覆盖：注入拦截、闲聊/拒答/安全停止、校验失败修复、OpsLoop 参数纠错与直出、
last_turn_args 拒答、max_attempts 兜底拒答、多轮历史注入。

数据集：data/eval/decision/golden.jsonl
运行：  .venv\\Scripts\\python.exe -m evals.tracks.decision_eval
"""
from __future__ import annotations

import json
import re

from evals import _harness as H
from evals._harness import _assert, _skip


def _models_equal(actual, expected) -> bool:
    """find_models 允许随机顺序，模型清单按无序集合比较。"""
    if actual is None:
        actual = []
    if not isinstance(actual, list) or not isinstance(expected, list):
        return False

    def norm(value):
        return re.sub(r"\s+", "", str(value or "")).casefold()

    return sorted(norm(x) for x in actual) == sorted(norm(x) for x in expected)


def _script_text(item):
    """脚本化响应：dict 自动序列化为 JSON；`{"$error": code}` 模拟模型传输层失败。"""
    if isinstance(item, dict) and "$error" in item:
        from provider.transport import ProviderError

        return ProviderError(str(item["$error"]))
    if isinstance(item, str):
        return item
    return json.dumps(item, ensure_ascii=False)


def _stub_search(query, domain=None, *, question=None, step=1):
    """确定性检索桩：返回固定证据，避免离线轨依赖 Ollama / Chroma / reranker。"""
    from common.word_dict import DOMAIN_MAP
    from retrieval.service import SearchKnowledgeResult

    file_name = DOMAIN_MAP.get(domain or "", "不染一尘品牌介绍.txt")
    return SearchKnowledgeResult(
        ok=True, query=query, domain=domain, step=step,
        evidence=[{
            "cid": f"s{step}-r1", "rank": 1, "file": file_name, "score": 0.92,
            "text": "【评测桩】不染一尘整机保修 2 年，核心部件保修 3 年；"
                    "官方服务热线 400-860-1314。",
        }],
        n_candidates=3, n_kept=1, full_kb=domain is None,
        score_kind="rerank",
    )


def _build_registry():
    """复用新服务架构的 ToolTemplate.run（含 validate_args → execute），仅检索本体用桩。"""
    from ops import ExecutorRegistry
    from service import SERVICE_MANIFEST, bootstrap_services

    bootstrap_services()

    def knowledge_search(ctx, args):
        return SERVICE_MANIFEST["knowledge_search"].run(
            ctx, args, search_fn=_stub_search)

    return ExecutorRegistry({
        "knowledge_search": knowledge_search,
        "find_models": SERVICE_MANIFEST["find_models"].run,
        "service_point": SERVICE_MANIFEST["service_point"].run,
    })


def _check_expect(expect: dict, record: dict, reply: str, client) -> list[str]:
    problems: list[str] = []

    def add(msg: str) -> None:
        problems.append(msg)

    route = record.get("route") or {}
    route_ops = route.get("ops") or {}
    understanding = record.get("understanding") or {}
    decision = record.get("decision_loop") or {}
    ops = record.get("ops_loop") or {}
    path = record.get("path") or []
    context = record.get("context") or []
    actual_op = route_ops.get("op") or understanding.get("ops") or None
    decision_statuses = [a.get("status") for a in (decision.get("attempt_log") or [])]
    ops_statuses = [a.get("status") for a in (ops.get("attempt_log") or [])]
    rounds = (record.get("retrieval") or {}).get("rounds") or []
    exec_nodes = [n for n in path if n.get("node") == "ops.exec"]
    exec_called = [n for n in exec_nodes if n.get("status") in ("ok", "degraded")]

    checks = {
        "branch": lambda v: record.get("branch"),
        "tag": lambda v: record.get("tag"),
        "domain": lambda v: understanding.get("domain"),
        "safety": lambda v: understanding.get("safety"),
        "emotion": lambda v: understanding.get("emotion"),
        "rewrite_changed": lambda v: bool(understanding.get("rewrite_changed")),
        "op": lambda v: actual_op,
        "decision_loop_state": lambda v: decision.get("state"),
        "decision_loop_stop_reason": lambda v: decision.get("stop_reason"),
        "decision_loop_attempts": lambda v: int(decision.get("attempts") or 0),
        "decision_loop_statuses": lambda v: decision_statuses,
        "ops_loop_state": lambda v: ops.get("state"),
        "ops_loop_stop_reason": lambda v: ops.get("stop_reason"),
        "ops_loop_attempts": lambda v: int(ops.get("attempts") or 0),
        "ops_loop_statuses": lambda v: ops_statuses,
        "ops_exec_count": lambda v: len(exec_called),
        "route_ops_outcome": lambda v: route_ops.get("outcome"),
        "direct_reply": lambda v: bool(route_ops.get("direct_reply")),
        "route_fallback_kind": lambda v: (route.get("fallback") or {}).get("kind"),
        "refuse_reason": lambda v: (decision.get("refuse_reason")
                                    or ops.get("refuse_reason")),
        "llm_calls": lambda v: len(record.get("llm_calls") or []),
        "retrieval_rounds": lambda v: len(rounds),
        "retrieval_domains": lambda v: [r.get("domain") for r in rounds],
        "n_models": lambda v: route_ops.get("n_models"),
        "service_point_city": lambda v: route_ops.get("city"),
        "service_point_n_points": lambda v: route_ops.get("n_points"),
        "reply_equals": lambda v: reply,
    }
    for key, getter in checks.items():
        if key not in expect:
            continue
        want = expect[key]
        got = getter(want)
        if got != want:
            add(f"{key} 应为 {want!r}，实际 {got!r}")

    for key in ("reply_contains", "reply_not_contains"):
        if key not in expect:
            continue
        words = expect[key] or []
        if key == "reply_contains":
            missing = [w for w in words if w not in reply]
            if missing:
                add(f"回复缺少 {missing!r}（回复：{reply[:120]!r}）")
        else:
            hit = [w for w in words if w in reply]
            if hit:
                add(f"回复不应包含 {hit!r}（回复：{reply[:120]!r}）")

    if "route_models_equals" in expect:
        got = route_ops.get("models")
        if not _models_equal(got, expect["route_models_equals"]):
            add(f"route_models_equals 应为 {expect['route_models_equals']!r}，"
                f"实际 {got!r}")

    if "ops_exec_skipped_by" in expect:
        skipped = [n.get("by") for n in exec_nodes if n.get("status") == "skipped"]
        if expect["ops_exec_skipped_by"] not in skipped:
            add(f"ops.exec skipped by 应含 {expect['ops_exec_skipped_by']!r}，"
                f"实际 {skipped!r}")

    if "history_msgs_min" in expect:
        first_ctx = context[0] if context else {}
        got = int(first_ctx.get("history_msgs") or 0)
        if got < int(expect["history_msgs_min"]):
            add(f"首轮模型调用的 history_msgs 应 ≥ {expect['history_msgs_min']}，"
                f"实际 {got}")

    if expect.get("consume_all_scripts") and client._responses:
        add(f"还有 {len(client._responses)} 条脚本化响应未被消费")

    if record.get("aborted"):
        add("trace 标记 aborted=true（本轮未跑完）")
    return problems


def _run_case(case: dict) -> tuple[list[tuple[int, list[str], dict, str]], int]:
    from context import store as session_store  # noqa: F401
    from provider.loop_provider import LoopProvider
    from provider.mock_client import MockLLMClient

    sid = "evals-dec-" + str(case["id"]).lower()
    results = []
    H.reset_session(sid)
    registry = _build_registry()
    try:
        for index, turn in enumerate(case.get("turns") or []):
            scripts = [_script_text(s) for s in (turn.get("scripts") or [])]
            client = MockLLMClient(responses=scripts)
            provider = LoopProvider(
                transport=client,
                config={"model": "mock-model", "temperature": 0.0},
            )
            # 脚本化离线轨默认禁用 SummaryStage 的隐式 LLM 调用；
            # 需要测摘要时在 case 上写 enable_summary=true（由契约轨先覆盖摘要路径）。
            summary_every_turns = None if case.get("enable_summary") else 10 ** 6
            result, record = H.run_workflow_turn(
                sid, turn.get("q") or "", provider=provider,
                ops_registry=registry, summary_every_turns=summary_every_turns)
            problems = _check_expect(turn.get("expect") or {}, record,
                                     result.text, client)
            results.append((index, problems, record, result.text))
    finally:
        H.reset_session(sid)
    return results, len(case.get("turns") or [])


def run():
    H.reset()
    H.ensure_isolation()
    print()
    print("=" * 72)
    print("轨道 2：确定性决策 / 工具循环轨（脚本化 LLM + 真实 Stage / 工具）")
    print("=" * 72)

    meta, cases = H.load_dataset(H.dataset_path("decision"))
    if meta is None:
        _skip(f"未找到评测集 {H.dataset_path('decision')}")
        return H.stats()
    _assert(len(cases) > 0, f"评测集加载成功（{len(cases)} 个场景）")
    ids = [c.get("id") for c in cases]
    _assert(len(ids) == len(set(ids)), "场景 id 唯一")

    for case in cases:
        cid = case.get("id")
        turns = case.get("turns") or []
        results, _ = _run_case(case)
        case_problems = []
        for index, problems, record, reply in results:
            if problems:
                case_problems.append(
                    f"turn{index + 1}: " + "；".join(problems)
                    + f"〔{H.trace_brief(record)}〕")
        # 单个场景在不同 turn 上各算一条断言（便于定位哪轮错）
        for index, problems, record, reply in results:
            label = f"{cid}#{index + 1}「{turns[index].get('q')}」"
            if problems:
                _assert(False, label + "：" + "；".join(problems)
                        + f"〔{H.trace_brief(record)}〕")
            else:
                _assert(True, label + " 通过"
                        + (f"〔{H.trace_brief(record)}〕" if record.get("branch") else ""))
    return H.stats()


if __name__ == "__main__":
    passed, total, skipped = run()
    raise SystemExit(0 if passed == total else 1)
