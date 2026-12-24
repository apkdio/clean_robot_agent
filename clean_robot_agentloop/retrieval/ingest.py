"""知识文档入库：读取 txt、切分、embedding 后写入 Chroma（同文件替换）。"""
from __future__ import annotations

import argparse
import hashlib
import os
import time
import uuid

from common.config import get_config, resolve_path
from common.embedding import get_embedding_model
from common.logging import get_logger
from retrieval.chunking import split_document_text

logger = get_logger("retrieval.ingest")

_TEXT_EXTS = (".txt",)


def supported_extensions() -> tuple[str, ...]:
    """当前入库支持的扩展名（热更新扫描复用同一闭集）。"""
    return _TEXT_EXTS


def _sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            digest.update(block)
    return digest.hexdigest()


def read_text_file(path: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            with open(path, "r", encoding=encoding) as f:
                return f.read().lstrip("\ufeff")
        except UnicodeDecodeError:
            continue
    raise ValueError("无法解码文本文件：%s" % path)


def _chunk_cfg() -> dict:
    return (get_config("rag") or {}).get("chunk") or {}


def _dense_retriever():
    from retrieval import dense_retriever
    return dense_retriever


def chunk_text(text: str, metadata: dict | None = None, *,
               chunk_cfg: dict | None = None):
    cfg = chunk_cfg if chunk_cfg is not None else _chunk_cfg()
    return split_document_text(
        text, metadata,
        chunk_size=int(cfg.get("chunk_size", 600)),
        chunk_overlap=int(cfg.get("chunk_overlap", 50)),
        separators=cfg.get("separators"),
    )


def _file_metadatas(collection, file_name: str) -> list[dict]:
    data = collection.get(where={"file_name": file_name}, include=["metadatas"])
    return list(data.get("metadatas") or [])


def ingest_file(file_path: str, *, collection=None, embed_client=None) -> dict:
    if not os.path.isfile(file_path):
        return {"status": "error", "file": file_path, "message": "File not found."}
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in _TEXT_EXTS:
        return {"status": "error", "file": os.path.basename(file_path),
                "message": "Unsupported extension: %s" % ext}
    file_name = os.path.basename(file_path)
    sha = _sha256(file_path)
    if sha is None:
        return {"status": "error", "file": file_name, "message": "SHA256 failed."}

    started = time.perf_counter()
    try:
        text = read_text_file(file_path)
    except ValueError as exc:
        return {"status": "error", "file": file_name, "message": str(exc)}
    metadata = {"source": file_name, "file_name": file_name, "file_sha256": sha}
    chunks = chunk_text(text, metadata)
    if not chunks:
        return {"status": "error", "file": file_name,
                "message": "Splitting returned no chunks."}

    store = collection if collection is not None else _dense_retriever().get_vector_collection()
    old_ids = list(store.get(where={"file_name": file_name}, include=[]).get("ids") or [])
    old_metas = _file_metadatas(store, file_name) if old_ids else []
    if old_ids and len(old_metas) == len(old_ids) and all(
            (m or {}).get("file_sha256") == sha for m in old_metas):
        return {"status": "skipped", "file": file_name, "chunks": len(old_ids),
                "sha256": sha, "elapsed": round(time.perf_counter() - started, 2)}

    embedder = embed_client if embed_client is not None else get_embedding_model()
    vectors = embedder.embed_documents([c.page_content for c in chunks])
    if len(vectors) != len(chunks):
        return {"status": "error", "file": file_name,
                "message": "Embedding count mismatch."}
    ids = [uuid.uuid4().hex for _ in chunks]
    store.add(ids=ids, embeddings=vectors,
              documents=[c.page_content for c in chunks],
              metadatas=[dict(c.metadata) for c in chunks])
    if old_ids:
        store.delete(ids=old_ids)
    if collection is None:
        from retrieval.sparse_retriever import invalidate_cache
        invalidate_cache()
    elapsed = round(time.perf_counter() - started, 2)
    logger.info("[Ingest] %s → %d chunks (%ss)", file_name, len(chunks), elapsed)
    return {"status": "ok", "file": file_name, "chunks": len(chunks),
            "sha256": sha, "elapsed": elapsed}


def default_data_dir() -> str:
    cfg = get_config("rag") or {}
    return str(resolve_path(cfg.get("data_dir", "data/knowledge")))


def ingest_directory(dir_path: str | None = None, *, collection=None,
                     embed_client=None) -> list[dict]:
    data_dir = dir_path or default_data_dir()
    if not os.path.isdir(data_dir):
        return [{"status": "error", "message": "Not a directory: %s" % data_dir}]
    results = []
    for entry in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, entry)
        if os.path.isfile(full) and entry.lower().endswith(_TEXT_EXTS):
            results.append(ingest_file(full, collection=collection,
                                       embed_client=embed_client))
    return results


def reset_collection(collection=None) -> int:
    store = collection if collection is not None else _dense_retriever().get_vector_collection()
    count = int(store.count())
    if count:
        store.delete(where={"file_name": {"$ne": "__never__"}})
    if collection is None:
        from retrieval.sparse_retriever import invalidate_cache
        invalidate_cache()
    return count


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="retrieval.ingest")
    parser.add_argument("--dir", default="")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args(argv)
    if args.reset:
        removed = reset_collection()
        print("reset: removed %d chunk(s)" % removed)
    results = ingest_directory(args.dir or None)
    for row in results:
        print("%(status)s %(file)s %(chunks)s chunks" % {
            "status": row.get("status"), "file": row.get("file", "-"),
            "chunks": row.get("chunks", 0)})
    return 0 if all(r.get("status") in ("ok", "skipped") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
