"""轨道 3：参数提取轨（真实模型，只跑 OpsLoop）。

目标工具由数据集固定（ctx.ops = {"name": op}），只评 OpsLoop 的参数抽取：
  - 模型输出的 args 是否满足期望（数值/字符串做规范化，dict 子集匹配）；
  - 工具执行后的效果是否命中（如 n_models / city / n_points）；
  - 缺参场景是否输出 answer 追问，而不是编造参数。

为保证一条用例严格 1 次真实请求：
  - executor 包装成 need_llm=False（收下参数即停）；
  - OpsLoopStage max_turns=2（knowledge_search 也允许首轮执行）；
  - 每条用例 SingleCallProvider，第二轮调用直接失败，不发请求；
  - 多轮参考信息用静态 history 夹具。

数据集：data/eval/params/golden.jsonl
基线：  data/eval/params/baseline.json（--save-baseline 要求工作区干净 / --compare）
运行：
  .venv\\Scripts\\python.exe -m evals.tracks.params_eval --e2e
  .venv\\Scripts\\python.exe -m evals.tracks.params_eval --e2e --compare
"""
from __future__ import annotations

import dataclasses
import sys

from evals import _harness as H
from evals import _real as R
from evals import _version as V
from evals._harness import _assert, _skip

PROJECT_ROOT = H.PROJECT_ROOT
_GOLDEN_FILE = H.dataset_path("params")
_BASELINE_FILE = PROJECT_ROOT / "data" / "eval" / "params" / "baseline.json"


def _stub_search(query, domain=None, *, question=None, step=1):
    """确定性检索桩：参数提取轨只关心 args，不依赖本地 Ollama 检索。"""
    from common.word_dict import DOMAIN_MAP
    from retrieval.service import SearchKnowledgeResult

    file_name = DOMAIN_MAP.get(domain or "", "不染一尘品牌介绍.txt")
    return SearchKnowledgeResult(
        ok=True, query=query, domain=domain, step=step,
        evidence=[{"cid": f"s{step}-r1", "rank": 1, "file": file_name,
                   "score": 0.9, "text": "【评测桩】知识库片段。"}],
        n_candidates=1, n_kept=1, full_kb=domain is None, score_kind="rerank",
    )


def _build_registry():
    from ops import ExecutorRegistry, OpReply
    from service import SERVICE_MANIFEST  # noqa: F401 - 触发 bootstrap_services
    from service.find_models.executor import execute_find_models
    from service.knowledge_search.executor import execute_knowledge_search
    from service.service_point.executor import execute_service_point

    def knowledge_search(ctx, args):
        return execute_knowledge_search(ctx, args, search_fn=_stub_search)

    def single_call(fn):
        def wrapped(ctx, args):
            result = fn(ctx, args)
            if isinstance(result, OpReply):
                return dataclasses.replace(result, need_llm=False)
            return result
        return wrapped

    return ExecutorRegistry({
        "knowledge_search": single_call(knowledge_search),
        "find_models": single_call(execute_find_models),
        "service_point": single_call(execute_service_point),
    })


def _args_empty(args: dict) -> bool:
    if not isinstance(args, dict) or not args:
        return True
    return all(value in (None, "", [], {}) for value in args.values())


def _check_expect(expect: dict, record: dict, reply: str,
                  calls: int) -> tuple[list[str], dict]:
    route_ops = (record.get("route") or {}).get("ops") or {}
    args = route_ops.get("args")
    args = args if isinstance(args, dict) else {}
    problems: list[str] = []
    checks: dict = {}

    if calls == 0:
        problems.append("未调用模型（calls=0）")

    if "args" in expect:
        mismatched = R.subset_mismatches(args, expect.get("args") or {})
        checks["args"] = not mismatched
        if mismatched:
            problems.append(f"args 不一致：{mismatched}")
    if "args_present" in expect:
        missing = [key for key in (expect.get("args_present") or [])
                   if _args_empty({key: args.get(key)})]
        checks["args_present"] = not missing
        if missing:
            problems.append(f"args 缺少字段 {missing}（实际 args={args}）")
    if "args_empty" in expect:
        want = bool(expect.get("args_empty"))
        got = _args_empty(args)
        checks["args_empty"] = (want == got)
        if want != got:
            problems.append(f"args 应为{'空' if want else '非空'}，实际 {args!r}")
    if "args_query_contains_any" in expect:
        query = str(args.get("query") or "")
        words = expect.get("args_query_contains_any") or []
        hit = any(word.lower() in query.lower() for word in words)
        checks["query"] = hit
        if not hit:
            problems.append(f"args.query 应含 {words} 之一，实际 {query!r}")
    if "effect" in expect:
        mismatched = R.subset_mismatches(route_ops, expect.get("effect") or {})
        checks["effect"] = not mismatched
        if mismatched:
            problems.append(f"执行效果不一致：{mismatched}")
    if "outcome" in expect:
        got = route_ops.get("outcome")
        checks["outcome"] = got == expect.get("outcome")
        if got != expect.get("outcome"):
            problems.append(f"outcome 应为 {expect.get('outcome')!r}，实际 {got!r}")
    if "direct_reply" in expect:
        got = bool(route_ops.get("direct_reply"))
        checks["direct_reply"] = got == bool(expect.get("direct_reply"))
        if got != bool(expect.get("direct_reply")):
            problems.append(f"direct_reply 应为 {bool(expect.get('direct_reply'))}，实际 {got}")
    if "reply_nonempty" in expect:
        got = bool(str(reply or "").strip())
        checks["reply_nonempty"] = got == bool(expect.get("reply_nonempty"))
        if got != bool(expect.get("reply_nonempty")):
            problems.append("回复应为空/非空不符")
    if "branch" in expect and record.get("branch") != expect.get("branch"):
        problems.append(f"branch 应为 {expect.get('branch')!r}，"
                        f"实际 {record.get('branch')!r}")
    if record.get("aborted"):
        problems.append("trace 标记 aborted=true（本轮未跑完）")
    return problems, checks


def _expect_ref(expect: dict) -> str:
    keys = ("args", "args_present", "args_empty", "args_query_contains_any",
            "effect", "outcome", "direct_reply", "reply_nonempty", "branch")
    return H.digest_pairs([(k, expect.get(k)) for k in keys if k in expect])


def _run_row(row: dict, provider) -> tuple[list[str], dict, dict, str, dict]:
    from context.turn_context import TurnContext
    from stages.ops_loop import OpsLoopStage
    from trace import store as trace_store

    sid = "evals-prm-" + str(row["id"]).lower()
    H.reset_session(sid)
    wrapped = R.SingleCallProvider(provider)
    sink = R.HistorySink(row.get("history") or [])
    registry = _build_registry()
    reply = ""
    actual: dict = {}
    record: dict = {}
    checks: dict = {}
    try:
        stage = OpsLoopStage(provider=wrapped, history_source=sink,
                             registry=registry, max_turns=2)
        trace_store.begin_turn(sid, row.get("query") or "")
        aborted = True
        try:
            ctx = TurnContext.from_query(sid, row.get("query") or "")
            ctx.ops = {"name": row.get("op")}
            stage(ctx)
            reply = str((ctx.direct_answer or {}).get("text") or "")
            aborted = False
        finally:
            trace_store.end_turn(aborted=aborted, reply=reply)
        record = H.last_trace_record(sid)
        route_ops = (record.get("route") or {}).get("ops") or {}
        actual = {
            "args": route_ops.get("args") if isinstance(route_ops.get("args"), dict) else {},
            "outcome": route_ops.get("outcome"),
            "direct_reply": bool(route_ops.get("direct_reply")),
            "branch": record.get("branch"),
            "effect": {k: route_ops.get(k) for k in
                       ("city", "district", "n_points", "models", "n_models",
                        "total_matched", "filters")
                       if k in route_ops},
        }
        problems, checks = _check_expect(row.get("expect") or {}, record, reply,
                                         wrapped.calls)
    finally:
        H.reset_session(sid)
    return problems, actual, checks, reply, record


def _filter_rows(rows: list[dict], spec: str) -> list[dict]:
    wanted = {part.strip() for part in spec.split(",") if part.strip()}
    return [r for r in rows if r.get("id") in wanted]


def _print_detail(results: list[dict]) -> None:
    print("── 逐条明细 ──")
    for r in results:
        mark = "OK  " if not r["problems"] else "FAIL"
        actual = r["actual"]
        bit = f" [{r['kind']}" + (" · 不稳定" if r.get("unstable") else "") + "]" \
            if r["kind"] != "ok" or r.get("unstable") else ""
        extra = (" · " + "；".join(r["problems"])) if r["problems"] else ""
        print(f"  {mark} [{r['id']}] op={r['op']} 「{r['query']}」 "
              f"args={actual.get('args')} outcome={actual.get('outcome')}{bit}{extra}")


def _counts(results: list[dict]) -> dict:
    infra = [r for r in results if r["kind"] == "infra_error"]
    semantic = [r for r in results if r["kind"] != "infra_error"]
    must = [r for r in semantic if r["must_pass"]]
    args_total = sum(1 for r in semantic if "args" in r["checks"])
    args_hit = sum(1 for r in semantic if r["checks"].get("args") is True)
    effect_total = sum(1 for r in semantic if "effect" in r["checks"])
    effect_hit = sum(1 for r in semantic if r["checks"].get("effect") is True)
    return {
        "cases": len(results),
        "effective_cases": len(semantic),
        "infra_errors": len(infra),
        "model_fail": sum(1 for r in results if r["kind"] == "model_fail"),
        "tool_fail": sum(1 for r in results if r["kind"] == "tool_fail"),
        "semantic_fail": sum(1 for r in results if r["kind"] == "semantic_fail"),
        "exceptions": sum(1 for r in results if r["kind"] == "exception"),
        "unstable": sum(1 for r in results if r.get("unstable")),
        "must_pass_passed": sum(1 for r in must if not r["problems"]),
        "must_pass_total": len(must),
        "xfail": sum(1 for r in semantic if not r["must_pass"] and r["problems"]),
        "xpass": sum(1 for r in semantic if not r["must_pass"] and not r["problems"]),
        "args_matched": args_hit,
        "args_total": args_total,
        "effect_matched": effect_hit,
        "effect_total": effect_total,
    }


def _payload(results: list[dict], env: dict, requests_used: int,
             planned: int = 0, repeat: int = 1) -> dict:
    return {
        "baseline_v": 2,
        "counts": _counts(results),
        "ids": [r["id"] for r in results],
        "per_id": {r["id"]: {"pass": not r["problems"],
                             "must_pass": bool(r["must_pass"]),
                             "kind": r["kind"],
                             "unstable": bool(r.get("unstable")),
                             "expect_ref": r["expect_ref"]}
                   for r in results},
        "requests": {"planned": int(planned or len(results)),
                     "used": int(requests_used), "repeat": int(repeat)},
        "env": env,
    }


def _compare(payload: dict, env: dict) -> None:
    base = V.load_baseline(_BASELINE_FILE)
    if not base:
        print(f"\n[基线] 无基线快照 {_BASELINE_FILE}，跑一次 --save-baseline 才会有")
        return
    print("\n[基线对比]")
    cc, bc = payload["counts"], base.get("counts") or {}
    print(f"  必过：{cc['must_pass_passed']}/{cc['must_pass_total']}"
          f"  vs  基线 {bc.get('must_pass_passed', '?')}/{bc.get('must_pass_total', '?')}")
    print(f"  args 命中 {cc['args_matched']}/{cc['args_total']}"
          f" · 效果命中 {cc['effect_matched']}/{cc['effect_total']}"
          f" · xfail={cc['xfail']} / xpass={cc['xpass']}"
          f" · infra_error={cc['infra_errors']} / 不稳定={cc['unstable']}"
          f" · 请求 {payload['requests']['used']} 次")
    print("\n[基线环境]")
    V.compare_env(env, base.get("env") or {})
    diff = V.diff_per_id(base.get("per_id") or {}, payload["per_id"])
    print("\n[基线逐条]（按 id）")
    V.print_id_list("  回归（必过条目变红）", diff["regress"])
    V.print_id_list("  退步（未设必过条目由通过退回失败）", diff["back"])
    V.print_id_list("  改善（由不一致转为一致）", diff["improve"])
    V.print_id_list("  新增（基线无记录）", diff["added"])
    V.print_id_list("  未跑（基线有、本次没跑）", diff["missing"])
    V.print_id_list("  基础设施波动（infra_error，不判回归）", diff.get("infra") or [])


def run():
    H.reset()
    H.ensure_isolation()
    print()
    print("=" * 72)
    print("轨道 3：参数提取轨（真实模型 · OpsLoop args 抽取）")
    print("=" * 72)
    if R.skip_if_unavailable("参数提取轨"):
        return H.stats()

    meta, rows = H.load_dataset(_GOLDEN_FILE)
    if meta is None:
        _skip(f"未找到评测集 {_GOLDEN_FILE}")
        return H.stats()
    _assert(len(rows) > 0, f"评测集加载成功（{len(rows)} 条）")
    ids = [r.get("id") for r in rows]
    _assert(len(ids) == len(set(ids)), "用例 id 唯一")

    subset = False
    only = H.arg_value("--only")
    try:
        repeat = R.repeat_arg()
    except ValueError as exc:
        _assert(False, str(exc))
        return H.stats()
    if only:
        rows = _filter_rows(rows, only)
        subset = True
        _assert(len(rows) > 0, f"--only {only} 命中 {len(rows)} 条")
    if repeat != 1:
        subset = True

    planned = len(rows) * repeat
    budget = R.get_budget()
    try:
        R.budget_guard("参数提取轨", planned)
    except R.BudgetExceeded as exc:
        _assert(False, str(exc))
        return H.stats()
    if repeat != 1:
        print(f"  [重复] 每条用例重复 {repeat} 次以观察随机波动（请求 ×{repeat}）")
    warn = R.temperature_warning()
    if warn:
        print(f"  [随机] ⚠ {warn}")

    overrides = R.real_eval_overrides(
        "params", planned, budget, ops_max_turns=2, max_calls_per_case=1,
        executor_need_llm=False, history_mode="static_fixture", repeat=repeat)
    env = V.collect_env(("params",), eval_overrides=overrides)
    V.print_env(env)

    provider = R.build_real_provider(label="params", budget=budget)
    used_before = budget.used
    results = []
    for row in rows:
        repeats = []
        for _ in range(repeat):
            if budget.remaining <= 0:
                _assert(False, f"请求预算耗尽（{budget.used}/{budget.cap}），未执行 {row.get('id')}")
                break
            exc = None
            try:
                problems, actual, checks, reply, record = _run_row(row, provider)
            except Exception as error:  # noqa: BLE001
                exc = error
                problems = [f"执行异常：{type(error).__name__}: {error}"]
                actual, checks, reply, record = {}, {}, "", {}
            kind = R.classify_ops_failure(
                record, problems, exception=exc,
                aborted=bool(record.get("aborted")))
            repeats.append({"problems": problems, "actual": actual,
                            "checks": checks, "reply": reply,
                            "record": record, "kind": kind})
        if not repeats:
            break
        problems, kind, unstable = R.aggregate_repeats(repeats)
        first = repeats[0]
        verdict = row.get("verdict")
        fixed = bool(row.get("fixed"))
        results.append({
            "id": row["id"], "op": row.get("op"), "query": row.get("query") or "",
            "expect": row.get("expect") or {}, "verdict": verdict, "fixed": fixed,
            "must_pass": verdict == "pass" or fixed,
            "kind": kind, "unstable": unstable,
            "problems": problems, "actual": first["actual"],
            "checks": first["checks"], "reply": first["reply"],
            "record": first["record"],
            "expect_ref": _expect_ref(row.get("expect") or {}),
        })
    requests_used = budget.used - used_before
    _print_detail(results)

    counts = _counts(results)
    print()
    print("=" * 72)
    print("参数提取轨汇总（OpsLoop args）")
    print("=" * 72)
    print(f"  用例 {counts['cases']} 条 · 真实请求 {requests_used} 次"
          f"（预算剩余 {budget.remaining}/{budget.cap}）")
    print(f"  args 期望命中 : {counts['args_matched']}/{counts['args_total']}"
          f"（有效用例；infra_error={counts['infra_errors']} 不计入）")
    print(f"  执行效果命中  : {counts['effect_matched']}/{counts['effect_total']}")
    print(f"  失败归因      : model_fail={counts['model_fail']} · "
          f"tool_fail={counts['tool_fail']} · semantic_fail={counts['semantic_fail']} · "
          f"exceptions={counts['exceptions']} · infra_error={counts['infra_errors']} · "
          f"unstable={counts['unstable']}")
    print(f"  【回归门】必过 {counts['must_pass_passed']}/{counts['must_pass_total']} 通过"
          f"；其余 xfail={counts['xfail']}、xpass={counts['xpass']}")
    print("=" * 72)

    payload = _payload(results, env, requests_used, planned=planned, repeat=repeat)
    if "--save-baseline" in sys.argv:
        if subset:
            _assert(False, "子集/重复跑不能存基线（会把子集当成全量基线）")
        else:
            blockers = V.baseline_blockers(env)
            for blocker in blockers:
                print(f"  [基线] ✗ {blocker}")
            if blockers:
                _assert(False, "正式基线要求工作区干净（先提交再 --save-baseline）")
            else:
                V.write_baseline(_BASELINE_FILE, payload)
                print(f"[基线] 已写入 {_BASELINE_FILE}")
    if "--compare" in sys.argv:
        _compare(payload, env)

    regressions = [r for r in results
                   if r["must_pass"] and r["kind"] != "infra_error" and r["problems"]]
    infra = [r for r in results if r["kind"] == "infra_error"]
    if infra:
        print("  [基础设施] 以下条目因模型服务/网络/限流失败未形成判定（不计回归）：")
        for r in infra:
            print(f"    - {r['id']} 「{r['query']}」：{'；'.join(r['problems'])[:160]}")
    if regressions:
        for r in regressions:
            _assert(False, f"回归 {r['id']}「{r['query']}」[{r['kind']}] → "
                    + "；".join(r["problems"])
                    + f"〔{H.trace_brief(r['record'])}〕")
    else:
        _assert(True, f"参数提取轨必过条目全部通过"
                      f"（{counts['must_pass_passed']}/{counts['must_pass_total']}）")
    return H.stats()


if __name__ == "__main__":
    passed, total, skipped = run()
    raise SystemExit(0 if passed == total else 1)
