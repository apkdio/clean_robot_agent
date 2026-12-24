"""知识库热更新：周期性扫描知识目录，把文件增删改增量同步到 Chroma。

比对依据是文件 SHA256 快照（data/state/ingest_snapshot.json）；每次同步成功后，
再把「索引里现在是什么」追加一行到 data/state/kb_metadata.jsonl（逐文件 sha256 + chunk 数，
只增不改，历史即知识库版本记录）。跑在守护线程上，不阻塞 Flask 请求循环。
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid

from common.config import PROJECT_ROOT, get_config, resolve_path
from common.logging import get_logger
from retrieval import ingest as _ingest
from retrieval.lock import IngestLockTimeout, ingest_lock

logger = get_logger("retrieval.hot_ingest")

_SCAN_INTERVAL = 30 * 60
_SNAPSHOT_FILE = "data/state/ingest_snapshot.json"
_METADATA_FILE = "data/state/kb_metadata.jsonl"
KB_METADATA_VERSION = 2

_INGEST_LOCK = threading.Lock()
_THREAD_LOCK = threading.Lock()
_HOT_THREAD: threading.Thread | None = None


def _hot_cfg() -> dict:
    return (get_config("rag") or {}).get("hot_ingest") or {}


def _configured_interval() -> int:
    try:
        return max(1, int(_hot_cfg().get("interval_seconds", _SCAN_INTERVAL)))
    except (TypeError, ValueError):
        return _SCAN_INTERVAL


def _hot_enabled() -> bool:
    return bool(_hot_cfg().get("enabled", True))


def _knowledge_path() -> str:
    cfg = get_config("rag") or {}
    return str(resolve_path(cfg.get("data_dir", "data/knowledge")))


def _snapshot_path() -> str:
    return str(resolve_path(_hot_cfg().get("snapshot_path", _SNAPSHOT_FILE)))


def metadata_path() -> str:
    return str(resolve_path(_hot_cfg().get("metadata_path", _METADATA_FILE)))


# ──────────────────────────────────────────────────────────────────────────
# 快照
# ──────────────────────────────────────────────────────────────────────────

def load_snapshot() -> dict:
    path = _snapshot_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning("[HotIngest] Failed to load snapshot: %s", exc)
        return {}


def save_snapshot(snapshot: dict) -> None:
    path = _snapshot_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = "%s.%s.%s.tmp" % (path, os.getpid(), uuid.uuid4().hex[:8])
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def invalidate_snapshot() -> None:
    path = _snapshot_path()
    if os.path.isfile(path):
        os.remove(path)
        logger.info("[HotIngest] Snapshot invalidated")


# ──────────────────────────────────────────────────────────────────────────
# 知识库版本记录（只增不改）
# ──────────────────────────────────────────────────────────────────────────

def kb_fingerprint(file_list: dict) -> str:
    text = "\n".join(
        "%s:%s:%s" % (k, (v or {}).get("sha256"), (v or {}).get("chunks"))
        for k, v in sorted(file_list.items()))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def load_kb_metadata() -> dict:
    path = metadata_path()
    if not os.path.isfile(path):
        return {}
    last: dict = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = json.loads(line)
    except Exception as exc:  # noqa: BLE001
        logger.warning("[HotIngest] Failed to load kb metadata: %s", exc)
        return {}
    return last


def kb_metadata_version(record: dict) -> int:
    if not isinstance(record, dict):
        return 0
    if "schema_v" in record:
        try:
            return int(record.get("schema_v") or 0)
        except (TypeError, ValueError):
            return 0
    return 1 if "v" in record else 0


def append_kb_metadata(file_list: dict, ts: str = "") -> None:
    if not file_list:
        return
    record = {
        "schema_v": KB_METADATA_VERSION,
        "ts": ts or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "fingerprint": kb_fingerprint(file_list),
        "file_list": file_list,
    }
    try:
        path = metadata_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info("[HotIngest] kb metadata → %s（%d 文件，fp=%s）",
                    os.path.basename(path), len(file_list),
                    record["fingerprint"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("[HotIngest] Failed to append kb metadata: %s", exc)


# ──────────────────────────────────────────────────────────────────────────
# 索引统计 / 文件扫描 / 差异对比
# ──────────────────────────────────────────────────────────────────────────

def _collection():
    from retrieval.dense_retriever import get_vector_collection
    return get_vector_collection()


def chunks_by_file(names) -> dict:
    store = _collection()
    out = {}
    for name in names:
        try:
            data = store.get(where={"file_name": name}, include=[])
            out[name] = len(data.get("ids") or [])
        except Exception:  # noqa: BLE001
            out[name] = 0
    return out


def files_missing_from_index(scan: dict, counts: dict) -> list:
    return [rel for rel in scan if counts.get(os.path.basename(rel), 0) == 0]


def kb_file_list(scan: dict, counts: dict | None = None) -> dict:
    if counts is None:
        counts = chunks_by_file([os.path.basename(rel) for rel in scan])
    return {
        rel: {
            "sha256": sha256,
            "chunks": counts.get(os.path.basename(rel), 0),
            "ingested": counts.get(os.path.basename(rel), 0) > 0,
        }
        for rel, sha256 in scan.items()
    }


def _file_sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            digest.update(block)
    return digest.hexdigest()


def scan_files(data_dir: str) -> dict:
    """递归扫描 data_dir → {相对路径: sha256}，仅扫描当前入库支持的扩展名。"""
    exts = _ingest.supported_extensions()
    result = {}
    if not os.path.isdir(data_dir):
        return result
    for root, _dirs, files in os.walk(data_dir):
        for name in files:
            if not name.lower().endswith(exts):
                continue
            full = os.path.join(root, name)
            rel = os.path.relpath(full, data_dir)
            sha256 = _file_sha256(full)
            if sha256 is not None:
                result[rel] = sha256
    seen = {}
    for rel in result:
        base = os.path.basename(rel)
        if base in seen:
            logger.warning("[HotIngest] 子目录重名文件（身份键会冲突）：%s 与 %s",
                           seen[base], rel)
        else:
            seen[base] = rel
    return result


def diff_snapshot(old: dict, new: dict):
    added = {k: v for k, v in new.items() if k not in old}
    changed = {k: v for k, v in new.items() if k in old and old[k] != v}
    removed = [k for k in old if k not in new]
    return added, changed, removed


def change_detail(path: str) -> str:
    try:
        stat = os.stat(path)
        mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime))
        size = stat.st_size
    except OSError as exc:
        return "读取文件信息失败：%s" % exc
    try:
        with open(path, encoding="utf-8") as f:
            lines = sum(1 for _ in f)
    except Exception:  # noqa: BLE001
        lines = "?"
    return "mtime=%s | %sB / %s行 | git=%s" % (
        mtime, size, lines, _git_state_of(path))


def _git_state_of(path: str) -> str:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", os.path.abspath(path)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
            encoding="utf-8", timeout=5,
        )
    except Exception as exc:  # noqa: BLE001
        return "未知（git 不可用：%s）" % exc
    if out.returncode != 0:
        return "未知（git 返回 %s）" % out.returncode
    line = (out.stdout or "").strip()
    if not line:
        return "已提交（与 HEAD 一致）"
    return "未跟踪（新文件）" if line.split()[0] == "??" else "有未提交改动"


# ──────────────────────────────────────────────────────────────────────────
# 应用变更 / 缓存失效
# ──────────────────────────────────────────────────────────────────────────

def _ingest_file(path: str) -> dict:
    return _ingest.ingest_file(path)


def apply_changes(data_dir: str, added: dict, changed: dict, removed: list) -> dict:
    """根据文件差异增量同步 Chroma；失败不删旧 chunk，下轮快照不推进。"""
    store = _collection()
    results = {"added": 0, "changed": 0, "removed": 0, "failed": []}

    for rel in added:
        try:
            reply = _ingest_file(os.path.join(data_dir, rel))
            status = reply.get("status")
            if status in ("ok", "skipped"):
                results["added"] += 1
                logger.info("[HotIngest] added: %s (%d chunks%s)",
                            rel, reply.get("chunks", 0),
                            ", already indexed" if status == "skipped" else "")
            else:
                results["failed"].append(rel)
                logger.warning("[HotIngest] added 失败，跳过本轮: %s (%s)",
                               rel, reply.get("message"))
        except Exception as exc:  # noqa: BLE001
            results["failed"].append(rel)
            logger.warning("[HotIngest] added 异常: %s (%s)", rel, exc)

    for rel in changed:
        try:
            reply = _ingest_file(os.path.join(data_dir, rel))
            status = reply.get("status")
            if status in ("ok", "skipped"):
                results["changed"] += 1
                logger.info("[HotIngest] changed: %s (%d chunks)",
                            rel, reply.get("chunks", 0))
            else:
                results["failed"].append(rel)
                logger.warning(
                    "[HotIngest] changed 失败，旧 chunk 保持不动、下轮重试: %s (%s)",
                    rel, reply.get("message"))
        except Exception as exc:  # noqa: BLE001
            results["failed"].append(rel)
            logger.warning("[HotIngest] changed 异常，旧 chunk 保持不动: %s (%s)",
                           rel, exc)

    for rel in removed:
        file_name = os.path.basename(rel)
        try:
            store.delete(where={"file_name": file_name})
            results["removed"] += 1
            logger.info("[HotIngest] removed: %s", rel)
        except Exception as exc:  # noqa: BLE001
            results["failed"].append(rel)
            logger.warning("[HotIngest] removed 失败，下轮重试: %s (%s)",
                           rel, exc)

    return results


def invalidate_runtime_caches() -> None:
    """知识库变更后失效 BM25 缓存并重置检索器单例。"""
    from retrieval.hybrid_retriever import reset_hybrid_retriever
    from retrieval.sparse_retriever import invalidate_cache

    invalidate_cache()
    reset_hybrid_retriever()


# ──────────────────────────────────────────────────────────────────────────
# 周期执行
# ──────────────────────────────────────────────────────────────────────────

def run_once(data_dir: str | None = None) -> bool:
    """执行一次扫描 + 增量同步；有变更（或自愈）返回 True。"""
    data_dir = data_dir or _knowledge_path()
    if not os.path.isdir(data_dir):
        logger.warning("[HotIngest] knowledge dir missing: %s", data_dir)
        return False
    if not _INGEST_LOCK.acquire(blocking=False):
        logger.info("[HotIngest] another ingest in progress, skip this cycle")
        return False
    try:
        try:
            with ingest_lock(timeout=0):
                return _run_once_locked(data_dir)
        except IngestLockTimeout:
            logger.info("[HotIngest] another process ingest in progress, skip this cycle")
            return False
    finally:
        _INGEST_LOCK.release()


def _run_once_locked(data_dir: str) -> bool:
    old = load_snapshot()
    new = scan_files(data_dir)
    added, changed, removed = diff_snapshot(old, new)

    counts = chunks_by_file([os.path.basename(rel) for rel in new])
    for rel in files_missing_from_index(new, counts):
        if rel not in added and rel not in changed:
            logger.warning(
                "[HotIngest] 索引里没有该文件的 chunk，按 changed 重入：%s", rel)
            changed[rel] = new[rel]

    if not (added or changed or removed):
        if not new and not os.path.isfile(_snapshot_path()):
            logger.warning(
                "[HotIngest] snapshot invalidated with empty dir, invalidate indexes")
            invalidate_runtime_caches()
            save_snapshot(new)
        logger.info("[HotIngest] No changes detected")
        return False

    logger.info("[HotIngest] added=%d changed=%d removed=%d",
                len(added), len(changed), len(removed))
    for kind, rels in (("added", list(added)),
                       ("changed", list(changed)),
                       ("removed", list(removed))):
        for rel in rels:
            if kind == "removed":
                logger.info(
                    "[HotIngest] 变更明细：removed %s | 已从目录消失，按记录删其 chunk",
                    rel)
            else:
                logger.info("[HotIngest] 变更明细：%s %s | %s", kind, rel,
                            change_detail(os.path.join(data_dir, rel)))

    results = apply_changes(data_dir, added, changed, removed)
    if any(results.get(k) for k in ("added", "changed", "removed")):
        invalidate_runtime_caches()

    failed = set(results.get("failed") or [])
    if failed:
        logger.warning("[HotIngest] 本轮有 %d 个文件未同步，快照不推进：%s",
                       len(failed), sorted(failed))
    snapshot = {k: v for k, v in new.items() if k not in failed}
    # 删除失败的文件保留旧条目，下轮还能被 diff 捕捉到并重试删除。
    for rel in failed:
        if rel in old and rel not in new:
            snapshot[rel] = old[rel]
    save_snapshot(snapshot)

    synced = {rel: sha for rel, sha in new.items() if rel not in failed}
    counts = chunks_by_file([os.path.basename(rel) for rel in synced])
    append_kb_metadata(kb_file_list(synced, counts))
    return True


def hot_ingest_loop(data_dir: str | None = None,
                    interval: int | None = None) -> None:
    data_dir = data_dir or _knowledge_path()
    interval = _configured_interval() if interval is None else max(1, int(interval))
    logger.info("[HotIngest] Started, interval=%ds dir=%s", interval, data_dir)
    while True:
        try:
            run_once(data_dir)
        except Exception as exc:  # noqa: BLE001
            logger.error("[HotIngest] cycle failed: %s", exc)
        time.sleep(interval)


def start_hot_ingest(data_dir: str | None = None,
                     interval: int | None = None) -> threading.Thread | None:
    """启动热更新守护线程（同一进程只启动一个；配置禁用时返回 None）。"""
    global _HOT_THREAD
    if not _hot_enabled():
        logger.info("[HotIngest] disabled by config")
        return None
    with _THREAD_LOCK:
        if _HOT_THREAD is not None and _HOT_THREAD.is_alive():
            return _HOT_THREAD
        thread = threading.Thread(
            target=hot_ingest_loop,
            args=(data_dir or _knowledge_path(), interval),
            daemon=True,
            name="hot-ingest",
        )
        _HOT_THREAD = thread
        thread.start()
        return thread
