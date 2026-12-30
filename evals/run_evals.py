"""ALV（AgentLoop / DecisionLoop）评测聚合入口。

四条轨道：
  轨道 0 契约/编排轨：contract（纯规则自检）+ decision（脚本化 LLM + 真实 Stage/工具）
  轨道 1 检索轨：本地 embedding + reranker，无需 LLM
  轨道 2 context 轨：真实 OpenRouter NVIDIA 模型，只跑 DecisionLoop（状态机 + 目标工具）
  轨道 3 参数提取轨：真实模型，只跑 OpsLoop（args 抽取）

真实模型两轨共享进程级请求预算（默认上限 40 次，AGENTLOOP_EVAL_REQUEST_CAP 可覆盖），
每条用例严格 1 次请求；未加 --e2e 时跳过。
数据集位于 data/eval/<track>/golden.jsonl（本地、gitignore）；缺失时对应轨跳过，
若选中的数据评测轨全部未执行则退出码 2（没验证 ≠ 验证通过）。

用法（在项目根目录下）：
  .venv\\Scripts\\python.exe -m evals.run_evals
  .venv\\Scripts\\python.exe -m evals.run_evals --e2e
  .venv\\Scripts\\python.exe -m evals.run_evals --track contract,decision
"""
from __future__ import annotations

import sys

from evals import _harness as H
from evals import _real as R
from evals.tracks import context_eval, contract, decision_eval, params_eval, retrieval_eval

MODULES = (
    ("contract", "轨道 0：契约自检（纯规则）", contract),
    ("decision", "轨道 0：契约/编排轨（脚本化决策与工具循环）", decision_eval),
    ("retrieval", "轨道 1：检索质量评测（本地检索）", retrieval_eval),
    ("context", "轨道 2：context 轨（DecisionLoop 状态机 + 目标工具）", context_eval),
    ("params", "轨道 3：参数提取轨（OpsLoop args）", params_eval),
)


def _selected(only: str | None) -> list[str]:
    if not only:
        return [key for key, _name, _mod in MODULES]
    wanted = [part.strip() for part in only.split(",") if part.strip()]
    known = {key for key, _name, _mod in MODULES}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise ValueError(f"未知评测轨：{','.join(unknown)}（可选：{','.join(sorted(known))}）")
    return wanted


def main() -> int:
    from evals._version import collect_env, format_env_line

    try:
        selected = _selected(H.arg_value("--track"))
    except ValueError as exc:
        print(f"[评测] {exc}")
        return 2

    budget = R.start_budget()
    H.ensure_isolation()
    env = collect_env(tuple(selected),
                      verify_index=("retrieval" in selected and H.E2E))
    print("[版本] " + format_env_line(env))
    print(f"[模型] {env['model'].get('provider')}/{env['model'].get('model')} "
          f"@ {env['model'].get('url')} "
          f"(temperature={env['model'].get('temperature')})")
    print(f"[隔离] trace={H.RUNTIME_DIR / 'traces'} · context={H.RUNTIME_DIR / 'context'} "
          f"· 真实请求预算上限={budget.cap}")

    grand_p = grand_t = grand_s = 0
    data_t = 0
    data_tracks = {"decision", "retrieval", "context", "params"}
    for key, name, module in MODULES:
        if key not in selected:
            continue
        try:
            p, t, s = module.run()
        except Exception as exc:  # noqa: BLE001 - 一个轨崩了不该让整份报告消失
            print(f"\n[!] {name} 执行异常：{type(exc).__name__}: {exc}")
            p, t, s = 0, 1, 0
        grand_p += p
        grand_t += t
        grand_s += s
        if key in data_tracks:
            data_t += t

    print()
    print("#" * 72)
    if grand_t:
        print(f"# 总计：{grand_p}/{grand_t} 通过，跳过 {grand_s}", end="")
        if grand_p == grand_t:
            print("  ✔ 通过")
        else:
            print(f"  ✘ {grand_t - grand_p} 项失败")
    else:
        print(f"# 未执行任何用例（{grand_s} 个模块被跳过）")
    print("#" * 72)
    print(f"# 真实模型请求：{budget.used}/{budget.cap} 次")
    if not H.E2E:
        print("⚠ 未加 --e2e：检索轨与两条真实模型轨跳过（契约/编排轨仍已运行）。")
        print("  加 --e2e 才会运行需要本地检索模型 / OpenRouter 模型的全量评测。")
    selected_has_data = bool(set(selected) & data_tracks)
    if selected_has_data and data_t == 0:
        print("# 退出码 2：选中的数据集评测轨全部跳过（数据集尚未产出或文件缺失）——没验证 ≠ 验证通过")
        return 2
    if grand_t == 0:
        print("# 退出码 2：没有执行任何用例（没验证 ≠ 验证通过）")
        return 2
    return 0 if grand_p == grand_t else 1


if __name__ == "__main__":
    sys.exit(main())
