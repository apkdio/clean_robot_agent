"""第五轨：公共语义词表判别（match）质量轨。

数据在 data/eval/match/golden.jsonl（本地数据，已 gitignore）：
  一行一条 case；首行 `_meta` 带 v / stage_ver / floor。
  - `kind=exact`：应被精确词命中，进硬门禁。
  - `kind=negative`：不应命中，进硬门禁。
  - `kind=semantic`：精确词未命中、期望混合召回命中；首版只出报表，不判红（shadow 未上线）。

直接调用 service.hybrid_match.score()，不走完整对话；这样 shadow 模式下也能评候选质量。
需要 bge-m3（Ollama）和 BM25，加 --e2e 运行：
  .venv\\Scripts\\python.exe test_scripts/eval/test_match_eval.py --e2e
"""
import json
import os
import shutil
import sys
from collections import defaultdict

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(os.path.dirname(_SCRIPT_DIR)) not in sys.path:
    sys.path.insert(0, os.path.dirname(os.path.dirname(_SCRIPT_DIR)))

from test_scripts._runner import *
from test_scripts.eval.match_stages import stage_digest, stage_words
from service import hybrid_match as hm

_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_GOLDEN_FILE = os.path.join(_ROOT, "data", "eval", "match", "golden.jsonl")
_BASELINE_FILE = os.path.join(_ROOT, "data", "eval", "match", "baseline.json")
_PREV_BASELINE_FILE = os.path.join(_ROOT, "data", "eval", "match", "baseline.prev.json")
_SUPPORTED_V = 1


def _load():
    if not os.path.isfile(_GOLDEN_FILE):
        return None, []
    with open(_GOLDEN_FILE, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    meta = rows[0] if rows and rows[0].get("_meta") else {}
    return meta, [r for r in rows if not r.get("_meta")]


def _check_meta(meta, cases):
    _assert_eq(meta.get("v"), _SUPPORTED_V, f"数据集版本可读（v={meta.get('v')}）")
    _assert_eq(meta.get("track"), "match", "数据集 track=match")
    _assert(len(cases) > 0, f"评测集加载成功（{len(cases)} 条）")
    ids = [c.get("id") for c in cases]
    _assert_eq(len(ids), len(set(ids)), "case id 唯一")
    floor = meta.get("floor") or {}
    cur = {}
    for stage, want in (meta.get("stage_ver") or {}).items():
        words = stage_words(stage)
        if not words:
            _assert(False, f"stage {stage} 没有词表")
            continue
        got_floor = float(hm._floor(stage))
        cur[stage] = stage_digest(stage, words, got_floor)
        if abs(got_floor - float(floor.get(stage, got_floor))) > 1e-9:
            _assert(False, f"stage {stage} floor 与数据集不一致：{got_floor} != {floor.get(stage)}")
    stale = {s: {"数据集": want, "当前": cur.get(s)} for s, want in (meta.get("stage_ver") or {}).items()
             if cur.get(s) != want}
    _assert_eq(stale, {}, "stage 词表/floor 未变；变了要重新生成并升数据集版本")


def _run_case(case):
    words = stage_words(case["stage"])
    if not words:
        return None, "没有词表"
    return hm.score(case["query"], words, stage=case["stage"]), ""


def _baseline_payload(meta, records, stats_by_stage):
    from test_scripts.version_store import pin

    counts = {
        "cases": len(records),
        "exact": sum(1 for r in records if r["kind"] == "exact"),
        "semantic": sum(1 for r in records if r["kind"] == "semantic"),
        "negative": sum(1 for r in records if r["kind"] == "negative"),
        "hard_fail": sum(1 for r in records if r["gate"] == "hard" and not r["ok"]),
        "semantic_gap": sum(1 for r in records
                            if r["kind"] == "semantic" and not r["ok"]),
        "stages": {s: dict(v) for s, v in stats_by_stage.items()},
    }
    return {"baseline_v": 2, "pinned": pin("match"),
            "counts": counts, "ids": [r["id"] for r in records],
            "per_id": {r["id"]: {"got": r["got"], "expect": r["expect"],
                                 "kind": r["kind"], "gate": r["gate"]} for r in records},
            "env": {"floor": meta.get("floor") or {},
                    "stage_ver": meta.get("stage_ver") or {},
                    "sources": meta.get("sources") or []}}


def _save_baseline(meta, records, stats_by_stage):
    os.makedirs(os.path.dirname(_BASELINE_FILE), exist_ok=True)
    payload = _baseline_payload(meta, records, stats_by_stage)
    if os.path.isfile(_BASELINE_FILE):
        shutil.copyfile(_BASELINE_FILE, _PREV_BASELINE_FILE)
    with open(_BASELINE_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\n[基线] 已写入 {_BASELINE_FILE}（{len(records)} 条）")
    print(f"       环境：{payload['pinned'].get('code')} / "
          f"match {payload['pinned'].get('eval', {}).get('match')}")


def _compare_baseline(records):
    if not os.path.isfile(_BASELINE_FILE):
        print(f"\n[基线] 无基线文件 {_BASELINE_FILE}，跳过对比")
        return
    with open(_BASELINE_FILE, encoding="utf-8") as f:
        base = json.load(f)
    old = base.get("per_id") or {}
    changed = []
    for r in records:
        b = old.get(r["id"])
        if not b:
            changed.append((r["id"], "新增"))
        elif b.get("got") != r["got"]:
            changed.append((r["id"], f"{b.get('got')} → {r['got']}"))
    missing = sorted(set(old) - {r["id"] for r in records})
    print(f"\n[基线] {len(changed)} 条变化" + (f"，{len(missing)} 条未跑" if missing else ""))
    for item in changed[:20]:
        print("  - %s: %s" % item)
    if len(changed) > 20:
        print("  … 其余 %d 条略" % (len(changed) - 20))


def _print_metrics(stats):
    print("\n── 分 stage 指标 ──")
    print("%-26s %5s %5s %5s %5s %5s" % ("stage", "cases", "exact", "semantic", "neg", "gap/fp"))
    for stage in sorted(stats):
        s = stats[stage]
        print("%-26s %5d %5d %5d %5d %5s" % (
            stage, s["cases"], s["exact"], s["semantic"], s["negative"],
            "%d/%d" % (s["semantic_gap"], s["fp"])))


def run():
    reset()
    try:
        from test_scripts.version_store import dataset_warning
        warning = dataset_warning("match")
        if warning:
            print(f"  [版本] ⚠ {warning}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [版本] ⚠ 版本检查失败：{type(exc).__name__}: {exc}")

    meta, cases = _load()
    if meta is None:
        _skip(f"未找到 match 评测集 {_GOLDEN_FILE}（本地数据，已 gitignore）")
        return stats()
    if not E2E:
        _skip("match 音义判别需要 Ollama bge-m3 + BM25（加 --e2e 运行）")
        return stats()

    _check_meta(meta, cases)
    stats_by_stage = defaultdict(lambda: {
        "cases": 0, "exact": 0, "semantic": 0, "negative": 0,
        "semantic_gap": 0, "fp": 0,
    })
    hm.reset()
    degraded = 0
    records = []
    for case in cases:
        stage = case["stage"]
        kind = case.get("kind")
        gate = case.get("gate") or ("hard" if kind in ("exact", "negative") else "soft")
        expect = case.get("expect") or {}
        result, error = _run_case(case)
        s = stats_by_stage[stage]
        s["cases"] += 1
        s[kind] = s.get(kind, 0) + 1
        if result is None:
            _assert(False, f"{case['id']} {stage}：{error}")
            continue
        if result.degraded:
            degraded += 1
            _assert(False, f"{case['id']} {stage}：混合能力降级（degraded），当前结果不可用")
            continue

        exact_ok = bool(result.exact) == bool(expect.get("exact"))
        hit_ok = bool(result.hit) == bool(expect.get("hit"))
        ok = exact_ok and hit_ok
        got = {"hit": result.hit, "exact": result.exact, "score": round(result.score, 4)}
        records.append({"id": case["id"], "stage": stage, "kind": kind, "gate": gate,
                        "expect": expect, "got": got, "ok": ok})
        detail = (f"{case['id']} {stage}「{case['query']}」"
                  f" expect=hit:{expect.get('hit')}/exact:{expect.get('exact')}"
                  f" got=hit:{result.hit}/exact:{result.exact}/score:{result.score:.3f}")
        if gate == "hard":
            _assert(ok, detail)
        elif ok:
            print(f"  OK   {detail}")
        else:
            if expect.get("hit") and not result.hit:
                s["semantic_gap"] += 1
                print(f"  GAP  {detail}（语义正例漏召，首版不判红）")
            else:
                s["fp"] += 1
                print(f"  GAP  {detail}（语义样本行为不符）")

    if degraded:
        print(f"\n  混合能力降级 {degraded} 条：本轨结果不可作为基线")
    _print_metrics(stats_by_stage)

    if "--save-baseline" in sys.argv:
        from test_scripts.version_store import baseline_ready
        issues = baseline_ready("match")
        passed, total, _ = stats()
        if issues:
            for issue in issues:
                print(f"  [基线] ✗ {issue}")
            _assert(False, "正式基线要求干净工作区且数据集已登记")
        elif passed != total:
            _assert(False, "硬门禁未全绿，拒绝钉基线")
        else:
            _save_baseline(meta, records, stats_by_stage)
    if "--compare" in sys.argv:
        _compare_baseline(records)

    return stats()


if __name__ == "__main__":
    passed, total, skipped = run()
    sys.exit(0 if passed == total else 1)
