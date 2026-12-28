"""轨道 1：检索质量评测（直接调 retrieval.service.search_knowledge）。

对应外层原项目的检索轨：用 golden query 集衡量「正确工具参数下，检索层能不能把关键知识捞回来」。
AgentLoop 里域路由由主决策模型给出，所以每条 domain 用例显式带 `domain`（模型应选对的那种），
只评检索本身：hit@1/3/5、MRR、领域外无召回率。

数据集：data/eval/retrieval/golden.jsonl
基线：  data/eval/retrieval/baseline.json（--save-baseline / --compare）

运行（需 Ollama bge-m3 + Chroma + reranker 模型）：
  .venv\\Scripts\\python.exe -m evals.tracks.retrieval_eval --e2e
  .venv\\Scripts\\python.exe -m evals.tracks.retrieval_eval --e2e --save-baseline
  .venv\\Scripts\\python.exe -m evals.tracks.retrieval_eval --e2e --compare
"""
from __future__ import annotations

import os
import re
import sys

from evals import _harness as H
from evals import _version as V
from evals._harness import _assert, _assert_eq, _skip

PROJECT_ROOT = H.PROJECT_ROOT
_GOLDEN_FILE = H.dataset_path("retrieval")
_BASELINE_FILE = PROJECT_ROOT / "data" / "eval" / "retrieval" / "baseline.json"


def _id_num(value: str) -> int | None:
    match = re.fullmatch(r"RET-(\d+)", value or "")
    return int(match.group(1)) if match else None


def _filter_by_id(entries: list[dict], spec: str) -> list[dict]:
    ranges = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.fullmatch(r"RET-(\d+)(?:-(?:RET-)?(\d+))?", part, flags=re.I)
        if not match:
            raise ValueError(f"非法 id：{part}（应为 RET-001-RET-010 或 RET-003）")
        lo = int(match.group(1))
        hi = int(match.group(2)) if match.group(2) else lo
        ranges.append((min(lo, hi), max(lo, hi)))
    return [e for e in entries
            if _id_num(e.get("id")) is not None
            and any(lo <= _id_num(e["id"]) <= hi for lo, hi in ranges)]


def _first_rank(evidence: list[dict], keyword: str) -> int | None:
    for index, item in enumerate(evidence, 1):
        if keyword in str(item.get("text") or ""):
            return index
    return None


def _hit_at_k(ranks: list[int | None], ks=(1, 3, 5)) -> dict[int, float]:
    if not ranks:
        return {k: 0.0 for k in ks}
    return {k: sum(1 for r in ranks if r is not None and r <= k) / len(ranks)
            for k in ks}


def _mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)


def _fmt(ratio: float) -> str:
    return f"{ratio * 100:.1f}%"


def _expect_ref(row: dict) -> str:
    pairs = [(k, row.get(k)) for k in sorted(row)
             if k in ("type", "domain", "expect_file", "expect_keyword", "strict")]
    return H.digest_pairs(pairs)


def _compute(entries: list[dict]) -> tuple[list[dict], dict, list[str], list[str]]:
    from retrieval.service import search_knowledge

    records = []
    ranks: list[int | None] = []
    ood_zero = ood_total = 0
    strict_ood_fail: list[str] = []
    failed_queries: list[str] = []

    for row in entries:
        rid, query, kind = row["id"], row["query"], row["type"]
        rec = {"id": rid, "query": query, "type": kind, "ok": False,
               "detail": "", "expect_ref": _expect_ref(row)}
        if kind in ("domain", "model"):
            domain = row.get("domain")
            result = search_knowledge(query, domain=domain, record_chunks=False)
            evidence = list(result.evidence or [])
            rank = _first_rank(evidence, row["expect_keyword"])
            if result.ok:
                ranks.append(rank)
            else:
                failed_queries.append(f"{rid}: {result.error}")
            rec["ok"] = bool(result.ok and rank is not None and rank <= 5)
            file_ok = any(item.get("file") == row["expect_file"] for item in evidence)
            rec["detail"] = (
                f"domain={domain} 期望词 rank={rank} 召回={len(evidence)} "
                f"文件命中={'Y' if file_ok else 'N'} score={result.score_kind}"
                + (f" error={result.error}" if result.error else "")
            )
        else:  # out_of_domain
            ood_total += 1
            result = search_knowledge(query, record_chunks=False)
            recall = len(result.evidence or [])
            if recall == 0 and result.ok:
                ood_zero += 1
            if not result.ok:
                failed_queries.append(f"{rid}: {result.error}")
            rec["ok"] = bool(result.ok and recall == 0)
            rec["detail"] = f"召回={recall} full_kb={result.full_kb}"
            if row.get("strict") and recall > 0:
                strict_ood_fail.append(query)
        records.append(rec)

    metrics = {
        "hit_at_k": _hit_at_k(ranks, (1, 3, 5)),
        "mrr": _mrr(ranks),
        "no_recall_rate": (ood_zero, ood_total),
        "retrieval_total": len(ranks),
    }
    return records, metrics, strict_ood_fail, failed_queries


def _print_table(records: list[dict]) -> None:
    print("── 逐条明细 ──")
    for rec in records:
        mark = "OK  " if rec["ok"] else "FAIL"
        print(f"  {mark} [{rec['id']}] [{rec['type']:<13}] {rec['query']}  → {rec['detail']}")


def _print_metrics(metrics: dict) -> None:
    hit = metrics["hit_at_k"]
    zero, total = metrics["no_recall_rate"]
    print()
    print("=" * 72)
    print("检索质量评测汇总")
    print("=" * 72)
    print(f"  命中统计条数      : {metrics['retrieval_total']}")
    print(f"  hit@1 / @3 / @5   : {_fmt(hit[1])} / {_fmt(hit[3])} / {_fmt(hit[5])}")
    print(f"  MRR               : {metrics['mrr']:.4f}")
    print(f"  领域外无召回率    : {zero}/{total} = {_fmt(zero / total) if total else 'N/A'}")
    print("=" * 72)


def _env() -> dict:
    return V.collect_env(("retrieval",), verify_index=True)


def _payload(records: list[dict], metrics: dict, env: dict | None = None) -> dict:
    env = env or _env()
    return {
        "baseline_v": 1,
        "created_at": env.get("created_at"),
        "hit_at_1": round(metrics["hit_at_k"][1], 4),
        "hit_at_3": round(metrics["hit_at_k"][3], 4),
        "hit_at_5": round(metrics["hit_at_k"][5], 4),
        "mrr": round(metrics["mrr"], 4),
        "no_recall_rate": {"zero": metrics["no_recall_rate"][0],
                           "total": metrics["no_recall_rate"][1]},
        "retrieval_total": metrics["retrieval_total"],
        "ids": [r["id"] for r in records],
        "per_id": {r["id"]: {"pass": bool(r["ok"]), "expect_ref": r["expect_ref"]}
                   for r in records},
        "env": env,
    }


def _compare(records: list[dict], metrics: dict, env: dict | None = None) -> None:
    base = V.load_baseline(_BASELINE_FILE)
    if not base:
        print(f"\n[基线] 无基线文件 {_BASELINE_FILE}，跳过对比")
        return
    cur = _payload(records, metrics, env)
    print("\n[基线对比]（当前 - 基线，负值=回退）")
    for key in ("hit_at_1", "hit_at_3", "hit_at_5", "mrr"):
        print(f"  {key:<8}: {cur[key]:.4f}  vs  {base.get(key, '?')}"
              + (f"  ({cur[key] - base[key]:+.4f})"
                 if isinstance(base.get(key), (int, float)) else ""))
    cur_zero = cur["no_recall_rate"]
    base_zero = base.get("no_recall_rate") or {}
    print(f"  无召回率: {cur_zero['zero']}/{cur_zero['total']}  vs  "
          f"{base_zero.get('zero', '?')}/{base_zero.get('total', '?')}")
    base_ids, cur_ids = base.get("ids") or [], cur["ids"]
    if base_ids and set(base_ids) != set(cur_ids):
        print(f"  ⚠ id 集合与基线不同：基线 {len(base_ids)} 条 vs 本次 {len(cur_ids)} 条"
              " —— 聚合值不可直接比较，回归看逐条")
    print("\n[基线环境]")
    V.compare_env(cur["env"], base.get("env") or {})
    diff = V.diff_per_id(base.get("per_id") or {}, cur["per_id"])
    print("\n[基线逐条]（按 id）")
    V.print_id_list("  回归（基线过 → 本次不过）", diff["regress"])
    V.print_id_list("  改善（基线不过 → 本次过）", diff["improve"])
    V.print_id_list("  新增（基线无记录）", diff["added"])
    V.print_id_list("  未跑（基线有、本次没跑）", diff["missing"])


def run():
    H.reset()
    H.ensure_isolation()
    print()
    print("=" * 72)
    print("轨道 1：检索质量评测（search_knowledge）")
    print("=" * 72)
    if not H.E2E:
        _skip("检索质量评测需要 Ollama + Chroma + reranker 模型（加 --e2e 运行）")
        return H.stats()

    meta, entries = H.load_dataset(_GOLDEN_FILE)
    if meta is None:
        _skip(f"未找到评测集 {_GOLDEN_FILE}")
        return H.stats()
    _assert(len(entries) > 0, f"评测集加载成功（{len(entries)} 条）")

    ids = [e.get("id") for e in entries]
    _assert_eq(sum(1 for i in ids if not i), 0, "评测集每条都有 id")
    _assert_eq(sorted({i for i in ids if ids.count(i) > 1}), [], "评测集 id 唯一")

    only = H.arg_value("--only")
    if only:
        try:
            entries = _filter_by_id(entries, only)
        except ValueError as exc:
            _assert(False, f"--only 参数非法：{exc}")
            return H.stats()
        _assert(len(entries) > 0, f"--only {only} 命中 {len(entries)} 条")
    if entries:
        print(f"\n评测范围：{entries[0]['id']}–{entries[-1]['id']}（{len(entries)} 条）")

    env = _env()
    V.print_env(env)

    from common.config import get_config, resolve_path
    from common.word_dict import validate_knowledge_domains

    data_dir = resolve_path((get_config("rag") or {}).get("data_dir") or "data/knowledge")
    domain_problems = validate_knowledge_domains(str(data_dir))
    _assert_eq(domain_problems, [], "知识库文件与 DOMAIN_FILES 对齐")
    want_files = sorted({e.get("expect_file") for e in entries if e.get("expect_file")})
    missing_files = [f for f in want_files if not os.path.isfile(os.path.join(str(data_dir), f))]
    _assert_eq(missing_files, [], "评测集依赖的知识文件都在")

    records, metrics, strict_ood_fail, failed_queries = _compute(entries)
    _print_table(records)
    _print_metrics(metrics)
    _assert_eq(failed_queries, [], "检索接口均正常返回（无 tool_error / 降级失败）")
    for query in strict_ood_fail:
        _assert(False, f"严格领域外应零召回：{query}")
    if not strict_ood_fail:
        _assert(True, "严格领域外 query 均零召回")

    if "--save-baseline" in sys.argv:
        blockers = V.baseline_blockers(env)
        for blocker in blockers:
            print(f"  [基线] ✗ {blocker}")
        if blockers:
            _assert(False, "正式基线要求工作区干净（先提交再 --save-baseline）")
        else:
            payload = _payload(records, metrics, env)
            V.write_baseline(_BASELINE_FILE, payload)
            print(f"\n[基线] 已写入 {_BASELINE_FILE}（{len(records)} 条）")
    if "--compare" in sys.argv:
        _compare(records, metrics, env)
    return H.stats()


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
