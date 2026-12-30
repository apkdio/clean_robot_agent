"""评测环境指纹与基线对比：回答「指标变了，是代码 / 模型 / URL / 配置 / 知识库 / 评测集变了」。

正式基线（--save-baseline）要求工作区干净（代码版本可复现），不干净直接拒绝写入。
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

from evals._harness import PROJECT_ROOT, dataset_path, digest_pairs, evalset_meta, file_sha256

_CONFIG_FILES = ("config/agent.yaml", "config/rag.yaml", "config/chroma.yaml")
_DATA_FILES = (
    "data/find_models/models.json",
    "data/service_point/service_points.json",
)
_PROMPT_CONTRACT_FILES = (
    "common/word_dict.py",
    "common/prompts.py",
    "common/json_schema.py",
    "common/decision_contract.py",
    "context/builder.py",
    "stages/decision_loop.py",
    "stages/ops_loop.py",
    "stages/summary.py",
    "trace/schema.py",
    "service/base/tool_template.py",
)
_ENV_POLICY_KEYS = (
    "AGENTLOOP_PROVIDER_MAX_RETRIES",
    "AGENTLOOP_PROVIDER_RETRY_DELAY",
    "AGENTLOOP_EVAL_REQUEST_CAP",
    "AGENTLOOP_HOT_INGEST",
)
_MODEL_KEYS = (
    "provider", "base_url", "api_key_env", "model", "temperature", "max_tokens",
    "timeout_ms", "max_observation_chars",
    "decision_max_attempts", "ops_max_turns",
)


def _sha8(path: Path) -> str:
    return file_sha256(path)[:8] if path.is_file() else "missing"


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=15,
        )
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def collect_code() -> dict:
    commit = (_git("rev-parse", "--short", "HEAD") or "").strip() or "?"
    branch = (_git("rev-parse", "--abbrev-ref", "HEAD") or "").strip() or "?"
    status = _git("-c", "status.relativePaths=true", "status", "--porcelain", "--", ".")
    changed = []
    for line in (status or "").splitlines():
        if len(line) > 3:
            changed.append(line[3:].strip().replace("\\", "/"))
    diff = _git("diff", "--", ".") or ""
    staged = _git("diff", "--cached", "--", ".") or ""
    dirty_digest = (hashlib.sha1((diff + staged).encode("utf-8")).hexdigest()[:8]
                    if changed else "")
    return {
        "commit": commit,
        "branch": branch,
        "clean": not changed,
        "dirty": bool(changed),
        "changed": changed,
        "dirty_digest": dirty_digest,
    }


def collect_prompts() -> dict:
    """提示词版本：原始 prompt 文件 + 影响系统提示词的工具契约文件 + Stage 实际渲染结果。"""
    root = PROJECT_ROOT / "prompts"
    files = []
    pairs = []
    prompt_paths = sorted(path for path in root.iterdir() if path.is_file()) \
        if root.is_dir() else []
    for path in prompt_paths:
        sha = file_sha256(path)
        files.append({"file": path.name, "sha256": sha[:12]})
        pairs.append((path.name, sha))

    contract_paths = [PROJECT_ROOT / rel for rel in _PROMPT_CONTRACT_FILES]
    service_root = PROJECT_ROOT / "service"
    if service_root.is_dir():
        contract_paths += sorted(service_root.glob("*/tool.py"))
        contract_paths += sorted(service_root.glob("*/schema.py"))
    contract_files = []
    contract_pairs = []
    seen = set()
    for path in sorted(contract_paths):
        if not path.is_file():
            continue
        rel = os.path.relpath(path, PROJECT_ROOT).replace("\\", "/")
        if rel in seen:
            continue
        seen.add(rel)
        sha = file_sha256(path)
        contract_files.append({"file": rel, "sha256": sha[:12]})
        contract_pairs.append((rel, sha))

    rendered: dict = {}
    try:
        from common.config import (
            get_context_config,
            get_decision_config,
            get_loop_config,
        )
        from common.prompts import load_prompt, render_text
        from service import get_service_spec, render_tool_menu
        from stages.decision_loop import _default_system_prompt
        from stages.ops_loop import build_ops_loop_system_prompt
        from stages.summary import (
            DEFAULT_SUMMARY_SYSTEM_PROMPT,
            DEFAULT_SUMMARY_USER_PROMPT,
        )

        allowed = tuple(get_decision_config().get("allowed_ops") or ())
        if allowed:
            main_prompt = _default_system_prompt(allowed)
            rendered["decision_loop"] = {
                "sha256": hashlib.sha256(main_prompt.encode("utf-8")).hexdigest()[:12],
                "chars": len(main_prompt),
            }
            max_turns = int((get_loop_config() or {}).get("ops_max_turns") or 3)
            ops_prompts = {}
            for name in allowed:
                spec = get_service_spec(name) or {}
                tool = spec.get("tool")
                skill = tool.render() if tool is not None else ""
                system = build_ops_loop_system_prompt(name, skill, max_turns)
                ops_prompts[name] = {
                    "sha256": hashlib.sha256(system.encode("utf-8")).hexdigest()[:12],
                    "chars": len(system),
                }
            rendered["ops_loop"] = ops_prompts
            rendered["ops_loop_max_turns"] = max_turns
        summary_max_chars = int(
            (get_context_config() or {}).get("summary_max_chars") or 1000)
        summary_sys_tpl = load_prompt("summary_system", DEFAULT_SUMMARY_SYSTEM_PROMPT)
        summary_sys = render_text("summary_system", summary_sys_tpl,
                                  {"max_chars": summary_max_chars})
        summary_user_tpl = load_prompt("summary_user", DEFAULT_SUMMARY_USER_PROMPT)
        summary_user = render_text("summary_user", summary_user_tpl,
                                   {"previous_summary": "无", "messages": "无"})
        rendered["summary"] = {
            "system_sha256": hashlib.sha256(summary_sys.encode("utf-8")).hexdigest()[:12],
            "system_chars": len(summary_sys),
            "user_sha256": hashlib.sha256(summary_user.encode("utf-8")).hexdigest()[:12],
            "user_chars": len(summary_user),
            "summary_max_chars": summary_max_chars,
        }
    except Exception as exc:  # noqa: BLE001 - 渲染失败不能拦住评测，但必须显式可见
        rendered = {"error": f"{type(exc).__name__}: {exc}"}

    raw_fp = digest_pairs(pairs) if pairs else "none"
    contract_fp = digest_pairs(contract_pairs) if contract_pairs else "none"
    combined = digest_pairs([
        ("raw", raw_fp),
        ("contract", contract_fp),
        ("rendered", json.dumps(rendered, ensure_ascii=False, sort_keys=True)),
    ])
    return {
        "files": files,
        "raw_fingerprint": raw_fp,
        "contract_files": contract_files,
        "contract_fingerprint": contract_fp,
        "rendered": rendered,
        "fingerprint": combined,
    }


def collect_model() -> dict:
    """模型参数与 URL（只记录 api_key_env 名称，绝不记录密钥值）。"""
    try:
        from common.config import get_loop_config
        loop = get_loop_config() or {}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    out = {key: loop.get(key) for key in _MODEL_KEYS}
    out["url"] = out.get("base_url")
    return out


def collect_config() -> dict:
    files = []
    pairs = []
    for rel in _CONFIG_FILES:
        path = PROJECT_ROOT / rel
        sha = file_sha256(path) if path.is_file() else "missing"
        files.append({"file": rel, "sha256": sha[:12]})
        pairs.append((rel, sha))
    effective: dict = {}
    try:
        from common.config import get_config
        agent = get_config("agent") or {}
        rag = get_config("rag") or {}
        chroma = get_config("chroma") or {}
        embedding = dict(chroma.get("embedding") or {})
        embedding.pop("api_key", None)  # 配置里就算写了凭证也不进基线
        effective = {
            "loop": {key: (agent.get("loop") or {}).get(key) for key in _MODEL_KEYS},
            "context": agent.get("context") or {},
            "decision": agent.get("decision") or {},
            "rag": {
                "chunk": rag.get("chunk") or {},
                "retrieval": rag.get("retrieval") or {},
                "rerank": rag.get("rerank") or {},
                "data_dir": rag.get("data_dir"),
            },
            "chroma": {
                "persist_dir": chroma.get("persist_dir"),
                "collection_name": chroma.get("collection_name"),
                "embedding": embedding,
            },
        }
    except Exception as exc:  # noqa: BLE001
        effective = {"error": f"{type(exc).__name__}: {exc}"}
    return {"files": files, "fingerprint": digest_pairs(pairs),
            "effective": effective}


def collect_kb(verify_index: bool = False) -> dict:
    """知识库版本：目录内容哈希 + 热更新版本记录（逐文件 sha256/chunks）+ 索引是否同步。"""
    try:
        from common.config import get_config, resolve_path
        from retrieval.hot_ingest import kb_fingerprint, load_kb_metadata, scan_files

        data_dir = resolve_path((get_config("rag") or {}).get("data_dir") or "data/knowledge")
        scan = scan_files(str(data_dir))
        live = {os.path.basename(rel): sha for rel, sha in sorted(scan.items())}
        content_fp = digest_pairs(sorted(live.items()))
        record = load_kb_metadata()
        rec_files = record.get("file_list") or {}
        rec_by_name = {os.path.basename(rel): (value or {})
                       for rel, value in rec_files.items()}
        added = sorted(set(live) - set(rec_by_name))
        removed = sorted(set(rec_by_name) - set(live))
        changed = sorted(name for name in set(live) & set(rec_by_name)
                         if (rec_by_name[name].get("sha256") != live[name]))
        chunks_mismatch: list[str] = []
        verified_chunks = False
        index_note = ""
        if verify_index and record:
            try:
                from retrieval.hot_ingest import chunks_by_file
                counts = chunks_by_file(sorted(rec_by_name))
                verified_chunks = True
                chunks_mismatch = sorted(
                    name for name, value in rec_by_name.items()
                    if value.get("chunks") is not None
                    and int(counts.get(name, 0)) != int(value.get("chunks") or 0))
            except Exception as exc:  # noqa: BLE001
                index_note = f"chunk 数核对失败：{type(exc).__name__}: {exc}"
        in_sync = None
        if record:
            in_sync = not (added or removed or changed or chunks_mismatch)
        try:
            from retrieval.version import current_version
            kb_runtime_version = current_version()
        except Exception:  # noqa: BLE001
            kb_runtime_version = None
        return {
            "data_dir": os.path.relpath(str(data_dir), str(PROJECT_ROOT)).replace("\\", "/"),
            "files": len(live),
            "content_fingerprint": content_fp,
            "runtime_version": kb_runtime_version,
            "live_files": live,
            "record": {
                "schema_v": record.get("schema_v"),
                "ts": record.get("ts"),
                "fingerprint": record.get("fingerprint"),
                "fingerprint_recomputable": (
                    record.get("fingerprint") == kb_fingerprint(rec_files)
                    if record else None),
                "chunks": {name: value.get("chunks")
                           for name, value in sorted(rec_by_name.items())},
            },
            "index": {
                "in_sync": in_sync,
                "verified_chunks": verified_chunks,
                "added": added,
                "removed": removed,
                "changed": changed,
                "chunks_mismatch": chunks_mismatch,
                "note": index_note,
            },
        }
    except Exception as exc:  # noqa: BLE001 - 环境采集失败不能让评测崩掉，但必须显式可见
        return {"error": f"{type(exc).__name__}: {exc}"}


def collect_data() -> dict:
    out = {}
    for rel in _DATA_FILES:
        path = PROJECT_ROOT / rel
        item = {"sha256": _sha8(path)}
        if path.is_file():
            try:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                item["count"] = len(data) if isinstance(data, (list, dict)) else None
            except Exception:  # noqa: BLE001
                pass
        out[rel] = item
    return out


def collect_runtime() -> dict:
    try:
        from trace.schema import TRACE_VERSION
        trace_version = TRACE_VERSION
    except Exception:  # noqa: BLE001
        trace_version = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "trace_schema": trace_version,
        "env_policy": {key: os.environ.get(key, "(default)")
                       for key in _ENV_POLICY_KEYS},
    }


def collect_env(tracks: tuple[str, ...] = (), *, eval_overrides: dict | None = None,
                verify_index: bool = False) -> dict:
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime": collect_runtime(),
        "code": collect_code(),
        "prompts": collect_prompts(),
        "config": collect_config(),
        "model": collect_model(),
        "kb": collect_kb(verify_index=verify_index),
        "data": collect_data(),
        "evalsets": {track: evalset_meta(dataset_path(track)) for track in tracks},
        "eval": dict(eval_overrides or {}),
    }


def format_env_line(env: dict) -> str:
    code = env.get("code") or {}
    kb = env.get("kb") or {}
    model = env.get("model") or {}
    clean = "干净" if code.get("clean") else f"+{len(code.get('changed') or [])}未提交"
    return (
        "code %s@%s(%s) · model %s @ %s · prompts %s · config %s · kb fp=%s(%s文件) · data %s"
        % (
            code.get("commit", "?"), code.get("branch", "?"), clean,
            model.get("model", "?"), model.get("url", model.get("base_url", "?")),
            (env.get("prompts") or {}).get("fingerprint"),
            (env.get("config") or {}).get("fingerprint"),
            (kb.get("record") or {}).get("fingerprint") or kb.get("content_fingerprint", "?"),
            kb.get("files", "?"),
            ",".join(f"{k.split('/')[-1]}={v.get('sha256')}"
                     for k, v in (env.get("data") or {}).items()),
        )
    )


def print_env(env: dict) -> None:
    code = env.get("code") or {}
    print(f"  [代码] {code.get('commit')} @ {code.get('branch')} · "
          f"工作区={'干净' if code.get('clean') else '不干净'}"
          + ("" if code.get("clean")
             else f"（{len(code.get('changed') or [])} 项："
                  + "、".join((code.get('changed') or [])[:6]) + "）"))
    model = env.get("model") or {}
    if model.get("error"):
        print(f"  [模型] ⚠ 读取失败：{model['error']}")
    else:
        print(
            "  [模型] provider=%s model=%s url=%s temperature=%s max_tokens=%s "
            "timeout_ms=%s max_observation_chars=%s "
            "decision_max_attempts=%s ops_max_turns=%s api_key_env=%s"
            % tuple(model.get(k) for k in (
                "provider", "model", "url", "temperature", "max_tokens", "timeout_ms",
                "max_observation_chars", "decision_max_attempts",
                "ops_max_turns", "api_key_env")))
    cfg = env.get("config") or {}
    eff = cfg.get("effective") or {}
    print(f"  [配置] fp={cfg.get('fingerprint')} · "
          f"allowed_ops={((eff.get('decision') or {}).get('allowed_ops'))} · "
          f"context={eff.get('context')} · "
          f"retrieval={((eff.get('rag') or {}).get('retrieval'))} · "
          f"rerank={((eff.get('rag') or {}).get('rerank'))} · "
          f"chroma={eff.get('chroma')}")
    runtime = env.get("runtime") or {}
    if runtime:
        print(f"  [运行时] python={runtime.get('python')} · trace_schema=v{runtime.get('trace_schema')}"
              f" · env_policy={runtime.get('env_policy')}")
    prompts = env.get("prompts") or {}
    print(f"  [提示词] {len(prompts.get('files') or [])} 文件 raw_fp={prompts.get('raw_fingerprint')}"
          f" · 工具契约 fp={prompts.get('contract_fingerprint')}"
          f" · combined={prompts.get('fingerprint')}")
    rendered = prompts.get("rendered") or {}
    if rendered.get("error"):
        print(f"  [提示词渲染] ⚠ {rendered['error']}")
    elif rendered:
        print(f"  [提示词渲染] decision_loop={rendered.get('decision_loop')}"
              f" · ops_loop(max_turns={rendered.get('ops_loop_max_turns')})="
              f"{rendered.get('ops_loop')}")
        print(f"  [提示词渲染] summary={rendered.get('summary')}")
    kb = env.get("kb") or {}
    if kb.get("error"):
        print(f"  [知识库] ⚠ 指纹采集失败：{kb['error']}")
    else:
        record = kb.get("record") or {}
        index = kb.get("index") or {}
        print(f"  [知识库] {kb.get('files')} 文件 content_fp={kb.get('content_fingerprint')} "
              f"runtime_version={kb.get('runtime_version')} · "
              f"版本记录 ts={record.get('ts')} fp={record.get('fingerprint')} "
              f"可复算={record.get('fingerprint_recomputable')} "
              f"chunks={record.get('chunks')}")
        status = ("已同步" if index.get("in_sync") else
                  ("无记录" if index.get("in_sync") is None else "未同步"))
        print(f"  [索引] {status} · verified_chunks={index.get('verified_chunks')}"
              + (f" · 待处理 added={index.get('added')} removed={index.get('removed')} "
                 f"changed={index.get('changed')} chunks_mismatch={index.get('chunks_mismatch')}"
                 if index.get("in_sync") is False else "")
              + (f" · {index.get('note')}" if index.get("note") else ""))
    for name, meta in (env.get("evalsets") or {}).items():
        print(f"  [评测集] {name}: {meta.get('cases')} 条 "
              f"v={meta.get('version')} fp={meta.get('sha256')}")
    if env.get("eval"):
        print(f"  [评测覆盖] {env['eval']}")


def _flatten(value, prefix: str = "") -> dict:
    out = {}
    if isinstance(value, dict):
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    else:
        out[prefix] = value
    return out


def compare_env(cur: dict, base: dict) -> None:
    if not base:
        print("  基线未记录环境（旧格式）")
        return
    from evals._harness import print_id_list

    print(f"  基线采集于 {base.get('created_at', '?')}")
    cc, bc = cur.get("code") or {}, base.get("code") or {}
    print(f"  代码    : {cc.get('commit')}@{cc.get('branch')} "
          f"{'干净' if cc.get('clean') else '不干净'}"
          f"  vs  基线 {bc.get('commit')}@{bc.get('branch')} "
          f"{'干净' if bc.get('clean') else '不干净'}"
          + ("" if (cc.get("commit") == bc.get("commit")
                    and cc.get("dirty_digest") == bc.get("dirty_digest")) else "  ⚠ 已变"))
    cm, bm = cur.get("model") or {}, base.get("model") or {}
    model_keys = _MODEL_KEYS + ("url",)
    changed = {k: (bm.get(k), cm.get(k)) for k in model_keys
               if bm.get(k) != cm.get(k)}
    print(f"  模型    : {cm.get('provider')}/{cm.get('model')} @ {cm.get('url')}")
    if changed:
        for key, (old, new) in changed.items():
            print(f"    ⚠ {key}: {old!r} → {new!r}")
    cfg, bcfg = cur.get("config") or {}, base.get("config") or {}
    cfg_same = cfg.get("fingerprint") == bcfg.get("fingerprint")
    print(f"  配置    : fp={cfg.get('fingerprint')}  vs  基线 fp={bcfg.get('fingerprint')}"
          + ("" if cfg_same else "  ⚠ 已变"))
    if not cfg_same:
        cur_flat = _flatten(cfg.get("effective") or {})
        base_flat = _flatten(bcfg.get("effective") or {})
        diffs = [f"{k}: {base_flat.get(k)!r} → {cur_flat.get(k)!r}"
                 for k in sorted(set(cur_flat) | set(base_flat))
                 if cur_flat.get(k) != base_flat.get(k)]
        print_id_list("    配置项变化", diffs)
    crt, brt = cur.get("runtime") or {}, base.get("runtime") or {}
    if crt != brt:
        print(f"  运行时  : {crt}  vs  基线 {brt}  ⚠ 已变")
    pr, bpr = cur.get("prompts") or {}, base.get("prompts") or {}
    pr_changed = pr.get("fingerprint") != bpr.get("fingerprint")
    print(f"  提示词  : combined={pr.get('fingerprint')} raw={pr.get('raw_fingerprint')}"
          f" 契约={pr.get('contract_fingerprint')}"
          f"  vs  基线 combined={bpr.get('fingerprint')} raw={bpr.get('raw_fingerprint')}"
          f" 契约={bpr.get('contract_fingerprint')}"
          + ("  ⚠ 已变" if pr_changed else ""))
    if pr_changed:
        cr, br = pr.get("rendered") or {}, bpr.get("rendered") or {}
        if cr.get("decision_loop") != br.get("decision_loop"):
            print(f"    ⚠ decision_loop 渲染提示词: {br.get('decision_loop')} → {cr.get('decision_loop')}")
        co, bo = cr.get("ops_loop") or {}, br.get("ops_loop") or {}
        for name in sorted(set(co) | set(bo)):
            if co.get(name) != bo.get(name):
                print(f"    ⚠ ops_loop[{name}] 渲染提示词: {bo.get(name)} → {co.get(name)}")
        if cr.get("summary") != br.get("summary"):
            print(f"    ⚠ summary 渲染提示词: {br.get('summary')} → {cr.get('summary')}")
    ckb, bkb = cur.get("kb") or {}, base.get("kb") or {}
    crec, brec = ckb.get("record") or {}, bkb.get("record") or {}
    print(f"  知识库  : content_fp={ckb.get('content_fingerprint')} "
          f"record_fp={crec.get('fingerprint')} ts={crec.get('ts')} "
          f"runtime={ckb.get('runtime_version')}"
          f"  vs  基线 content_fp={bkb.get('content_fingerprint')} "
          f"record_fp={brec.get('fingerprint')} ts={brec.get('ts')} "
          f"runtime={bkb.get('runtime_version')}"
          + ("" if (ckb.get("content_fingerprint") == bkb.get("content_fingerprint")
                    and crec.get("fingerprint") == brec.get("fingerprint")) else "  ⚠ 已变"))
    cidx, bidx = ckb.get("index") or {}, bkb.get("index") or {}
    print(f"  索引    : in_sync={cidx.get('in_sync')}  vs  基线 {bidx.get('in_sync')}")
    cdata, bdata = cur.get("data") or {}, base.get("data") or {}
    for rel in sorted(set(cdata) | set(bdata)):
        ca, ba = cdata.get(rel) or {}, bdata.get(rel) or {}
        if ca != ba:
            print(f"  数据 {rel}: {ba.get('sha256')}({ba.get('count')}) → "
                  f"{ca.get('sha256')}({ca.get('count')})  ⚠ 已变")
    cur_ev = cur.get("evalsets") or {}
    base_ev = base.get("evalsets") or {}
    for name in sorted(set(cur_ev) | set(base_ev)):
        a, b = cur_ev.get(name) or {}, base_ev.get(name) or {}
        print(f"  评测集 {name}: {a.get('cases')} 条 fp={a.get('sha256')}"
              f"  vs  基线 {b.get('cases', '?')} 条 fp={b.get('sha256', '?')}"
              + ("" if a.get("sha256") == b.get("sha256") else "  ⚠ 已变"))
    if cur.get("eval") != base.get("eval"):
        print(f"  评测覆盖: {cur.get('eval')}  vs  基线 {base.get('eval')}")
    if not (cur.get("code") or {}).get("clean"):
        print("  ⚠ 工作区不干净：指标变化可能来自未提交改动")


def baseline_blockers(env: dict | None = None) -> list[str]:
    """正式基线要求工作区干净（代码版本可复现）。"""
    env = env or collect_env()
    code = env.get("code") or {}
    if code.get("clean"):
        return []
    changed = code.get("changed") or []
    shown = "、".join(changed[:8]) + ("…" if len(changed) > 8 else "")
    return [f"工作区不干净（{len(changed)} 项未提交/未跟踪）：{shown}——请先提交再 --save-baseline"]


# ──────────────────────────────────────────────────────────────
# 基线读写与逐条 diff
# ──────────────────────────────────────────────────────────────

def write_baseline(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prev = path.with_name("baseline.prev.json")
    if path.is_file():
        shutil.copyfile(path, prev)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_baseline(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _pass_of(value) -> bool:
    if isinstance(value, dict):
        return bool(value.get("pass"))
    return bool(value)


def diff_per_id(base_per_id: dict, cur_per_id: dict) -> dict:
    """按 id 比较通过状态；must_pass 退化算回归，infra_error 单列不判回归。"""
    def _must(value):
        return bool(value.get("must_pass")) if isinstance(value, dict) else None

    def _kind(value):
        return value.get("kind") if isinstance(value, dict) else None

    regress, back, improve, added, missing, infra = [], [], [], [], [], []
    for cid, cur_val in cur_per_id.items():
        cur_pass = _pass_of(cur_val)
        if cid not in base_per_id:
            added.append(cid)
            continue
        base_val = base_per_id[cid]
        base_pass = _pass_of(base_val)
        cur_kind, base_kind = _kind(cur_val), _kind(base_val)
        if "infra_error" in (cur_kind, base_kind):
            if base_pass != cur_pass or cur_kind != base_kind:
                infra.append(cid)
            continue
        cur_must = _must(cur_val)
        base_must = _must(base_val)
        if base_pass and not cur_pass:
            if base_must is False or cur_must is False:
                back.append(cid)
            else:
                regress.append(cid)
        elif not base_pass and cur_pass:
            improve.append(cid)
    for cid in base_per_id:
        if cid not in cur_per_id:
            missing.append(cid)
    return {"regress": sorted(regress), "back": sorted(back),
            "improve": sorted(improve), "added": sorted(added),
            "missing": sorted(missing), "infra": sorted(infra)}


def print_id_list(label: str, ids: list[str]) -> None:
    if not ids:
        print(f"{label}：无")
    elif len(ids) <= 12:
        print(f"{label}：{'、'.join(ids)}")
    else:
        print(f"{label}：{'、'.join(ids[:12])} …（共 {len(ids)} 条）")
