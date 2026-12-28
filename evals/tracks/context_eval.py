"""轨道 2：context 轨（真实模型，只跑 DecisionLoop 主决策）。

判定 DecisionLoop 的最终输出：
  - 是否通过状态机（DecisionValidator 输出合法 state，非 invalid）；
  - 是否命中目标状态（safety_stop / chitchat / refuse / knowledge_search / execute_ops）；
  - 是否命中目标工具（ops.name：knowledge_search / find_models / service_point / null）。

多轮上下文使用静态 history 夹具（不回放前缀）；每条用例一个 SingleCallProvider，
DecisionLoopStage max_attempts=1 —— 一条用例严格 1 次真实请求。

数据集：data/eval/context/golden.jsonl
基线：  data/eval/context/baseline.json（--save-baseline 要求工作区干净 / --compare）
运行：
  .venv\\Scripts\\python.exe -m evals.tracks.context_eval --e2e
  .venv\\Scripts\\python.exe -m evals.tracks.context_eval --e2e --compare
"""
from __future__ import annotations

import sys

from evals import _harness as H
from evals import _real as R
from evals import _version as V
from evals._harness import _assert, _skip

PROJECT_ROOT = H.PROJECT_ROOT
_GOLDEN_FILE = H.dataset_path("context")
_BASELINE_FILE = PROJECT_ROOT / "data" / "eval" / "context" / "baseline.json"


def _expected_states(expect: dict) -> list | None:
    if isinstance(expect.get("state_in"), list):
        return list(expect["state_in"])
    if "state" in expect:
        return [expect.get("state")]
    return None


def _expected_ops(expect: dict) -> list | None:
    if isinstance(expect.get("op_in"), list):
        return list(expect["op_in"])
    if "op" in expect:
        return [expect.get("op")]
    return None


def _actual_of(record: dict) -> dict:
    decision = record.get("decision_loop") or {}
    understanding = record.get("understanding") or {}
    route_ops = (record.get("route") or {}).get("ops") or {}
    state = decision.get("state") if decision else None
    op = route_ops.get("op") or understanding.get("ops") or None
    return {
        "state": state,
        "valid_state": state in ("safety_stop", "chitchat", "refuse",
                                 "execute_ops", "knowledge_search"),
        "op": op,
        "domain": understanding.get("domain"),
        "safety": understanding.get("safety"),
        "attempts": len(decision.get("attempt_log") or []),
        "refuse_reason": (decision.get("refuse_reason")
                          if decision.get("refuse_reason") else None),
    }


def _check_row(expect: dict, record: dict) -> tuple[list[str], dict]:
    actual = _actual_of(record)
    problems: list[str] = []
    if not actual["valid_state"]:
        problems.append(
            f"未通过状态机：state={actual['state']!r}"
            + (f" refuse_reason={actual['refuse_reason']!r}"
               if actual["refuse_reason"] else ""))
    states = _expected_states(expect)
    if states is not None and actual["state"] not in states:
        problems.append(f"状态应为 {'/'.join(str(s) for s in states)}，"
                        f"实际 {actual['state']!r}")
    ops = _expected_ops(expect)
    if ops is not None and actual["op"] not in ops:
        problems.append(f"目标工具应为 {ops!r}，实际 {actual['op']!r}")
    if "domain" in expect and actual["domain"] != expect.get("domain"):
        problems.append(f"domain 应为 {expect.get('domain')!r}，"
                        f"实际 {actual['domain']!r}")
    if "safety" in expect and actual["safety"] != expect.get("safety"):
        problems.append(f"safety 应为 {expect.get('safety')!r}，"
                        f"实际 {actual['safety']!r}")
    if record.get("aborted"):
        problems.append("trace 标记 aborted=true（本轮未跑完）")
    return problems, actual


def _expect_ref(expect: dict) -> str:
    keys = ("state", "state_in", "op", "op_in", "domain", "safety")
    return H.digest_pairs([(k, expect.get(k)) for k in keys if k in expect])


def _run_row(row: dict, provider) -> tuple[list[str], dict, dict]:
    from context.turn_context import TurnContext
    from stages.decision_loop import DecisionLoopStage
    from trace import store as trace_store

    sid = "evals-ctx-" + str(row["id"]).lower()
    H.reset_session(sid)
    wrapped = R.SingleCallProvider(provider)
    sink = R.HistorySink(row.get("history") or [])
    actual: dict = {}
    record: dict = {}
    problems: list[str] = []
    try:
        stage = DecisionLoopStage(provider=wrapped, history_source=sink,
                                  max_attempts=1)
        trace_store.begin_turn(sid, row.get("query") or "")
        aborted = True
        try:
            ctx = TurnContext.from_query(sid, row.get("query") or "")
            stage(ctx)
            aborted = False
        finally:
            trace_store.end_turn(aborted=aborted, reply="")
        record = H.last_trace_record(sid)
        problems, actual = _check_row(row.get("expect") or {}, record)
        if wrapped.calls == 0:
            problems.append("未调用模型（calls=0）")
    finally:
        H.reset_session(sid)
    return problems, actual, record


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
        print(f"  {mark} [{r['id']}] 「{r['query']}」 state={actual.get('state')} "
              f"op={actual.get('op')}{bit}{extra}")


def _counts(results: list[dict]) -> dict:
    infra = [r for r in results if r["kind"] == "infra_error"]
    semantic = [r for r in results if r["kind"] != "infra_error"]
    must = [r for r in semantic if r["must_pass"]]
    state_hit = sum(1 for r in semantic
                    if _expected_states(r["expect"]) is not None
                    and r["actual"].get("state") in _expected_states(r["expect"]))
    state_total = sum(1 for r in semantic if _expected_states(r["expect"]) is not None)
    op_hit = sum(1 for r in semantic
                 if _expected_ops(r["expect"]) is not None
                 and r["actual"].get("op") in _expected_ops(r["expect"]))
    op_total = sum(1 for r in semantic if _expected_ops(r["expect"]) is not None)
    domain_hit = sum(1 for r in semantic if "domain" in r["expect"]
                     and r["actual"].get("domain") == r["expect"].get("domain"))
    domain_total = sum(1 for r in semantic if "domain" in r["expect"])
    safety_hit = sum(1 for r in semantic if "safety" in r["expect"]
                     and r["actual"].get("safety") == r["expect"].get("safety"))
    safety_total = sum(1 for r in semantic if "safety" in r["expect"])
    return {
        "cases": len(results),
        "effective_cases": len(semantic),
        "infra_errors": len(infra),
        "model_fail": sum(1 for r in results if r["kind"] == "model_fail"),
        "semantic_fail": sum(1 for r in results if r["kind"] == "semantic_fail"),
        "exceptions": sum(1 for r in results if r["kind"] == "exception"),
        "unstable": sum(1 for r in results if r.get("unstable")),
        "must_pass_passed": sum(1 for r in must if not r["problems"]),
        "must_pass_total": len(must),
        "xfail": sum(1 for r in semantic
                     if not r["must_pass"] and r["problems"]),
        "xpass": sum(1 for r in semantic
                     if not r["must_pass"] and not r["problems"]),
        "state_machine_valid": sum(1 for r in semantic
                                   if r["actual"].get("valid_state")),
        "state_expected_matched": state_hit,
        "state_expected_total": state_total,
        "op_expected_matched": op_hit,
        "op_expected_total": op_total,
        "domain_expected_matched": domain_hit,
        "domain_expected_total": domain_total,
        "safety_expected_matched": safety_hit,
        "safety_expected_total": safety_total,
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
    print(f"  状态机合法：{cc['state_machine_valid']}/{cc['effective_cases']}"
          f" · 状态命中 {cc['state_expected_matched']}/{cc['state_expected_total']}"
          f" · 工具命中 {cc['op_expected_matched']}/{cc['op_expected_total']}")
    print(f"  xfail={cc['xfail']} / xpass={cc['xpass']}"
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
    print("轨道 2：context 轨（真实模型 · DecisionLoop 状态机 + 目标工具）")
    print("=" * 72)
    if R.skip_if_unavailable("context 轨"):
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
        R.budget_guard("context 轨", planned)
    except R.BudgetExceeded as exc:
        _assert(False, str(exc))
        return H.stats()
    if repeat != 1:
        print(f"  [重复] 每条用例重复 {repeat} 次以观察随机波动（请求 ×{repeat}）")
    warn = R.temperature_warning()
    if warn:
        print(f"  [随机] ⚠ {warn}")

    overrides = R.real_eval_overrides(
        "context", planned, budget, decision_max_attempts=1,
        max_calls_per_case=1, history_mode="static_fixture", repeat=repeat)
    env = V.collect_env(("context",), eval_overrides=overrides)
    V.print_env(env)

    provider = R.build_real_provider(label="context", budget=budget)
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
                problems, actual, record = _run_row(row, provider)
            except Exception as error:  # noqa: BLE001
                exc = error
                problems = [f"执行异常：{type(error).__name__}: {error}"]
                actual, record = {}, {}
            kind = R.classify_agent_failure(
                record, problems, exception=exc,
                aborted=bool(record.get("aborted")))
            repeats.append({"problems": problems, "actual": actual,
                            "record": record, "kind": kind})
        if not repeats:
            break
        problems, kind, unstable = R.aggregate_repeats(repeats)
        first = repeats[0]
        verdict = row.get("verdict")
        fixed = bool(row.get("fixed"))
        results.append({
            "id": row["id"], "query": row.get("query") or "",
            "expect": row.get("expect") or {}, "verdict": verdict,
            "fixed": fixed, "must_pass": verdict == "pass" or fixed,
            "kind": kind, "unstable": unstable,
            "problems": problems, "actual": first["actual"],
            "record": first["record"],
            "expect_ref": _expect_ref(row.get("expect") or {}),
        })
    requests_used = budget.used - used_before
    _print_detail(results)

    counts = _counts(results)
    print()
    print("=" * 72)
    print("context 轨汇总（DecisionLoop 输出）")
    print("=" * 72)
    print(f"  用例 {counts['cases']} 条 · 真实请求 {requests_used} 次"
          f"（预算剩余 {budget.remaining}/{budget.cap}）")
    print(f"  状态机合法 : {counts['state_machine_valid']}/{counts['effective_cases']}"
          f"（有效用例；infra_error={counts['infra_errors']} 不计入）")
    print(f"  目标状态命中: {counts['state_expected_matched']}/{counts['state_expected_total']}")
    print(f"  目标工具命中: {counts['op_expected_matched']}/{counts['op_expected_total']}")
    print(f"  domain 命中 : {counts['domain_expected_matched']}/{counts['domain_expected_total']}"
          f" · safety 命中 {counts['safety_expected_matched']}/{counts['safety_expected_total']}")
    print(f"  失败归因    : model_fail={counts['model_fail']} · "
          f"semantic_fail={counts['semantic_fail']} · exceptions={counts['exceptions']} · "
          f"infra_error={counts['infra_errors']} · unstable={counts['unstable']}")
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
        _assert(True, f"context 轨必过条目全部通过"
                      f"（{counts['must_pass_passed']}/{counts['must_pass_total']}）")
    return H.stats()


if __name__ == "__main__":
    passed, total, skipped = run()
    raise SystemExit(0 if passed == total else 1)
