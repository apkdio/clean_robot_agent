"""文档切分：优先编号条目切分，无编号条目时按分隔符递归切分。"""
from __future__ import annotations

import re

from retrieval.types import Document

_ENTRY_RE = re.compile(r"^\d+\.\s+")
_SECTION_RE = re.compile(r"^#{1,6}\s+")
_DEFAULT_SEPARATORS = ["\n\n", "\n", "。", ". ", " ", ""]


def _detect_entries(text: str) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    current_section = ""
    current_lines: list[str] = []
    started = False
    for line in (text or "").split("\n"):
        stripped = line.strip()
        if _SECTION_RE.match(stripped):
            if started and current_lines:
                entries.append((current_section, "\n".join(current_lines)))
                current_lines = []
                started = False
            current_section = stripped
            continue
        if _ENTRY_RE.match(stripped):
            if started and current_lines:
                entries.append((current_section, "\n".join(current_lines)))
            current_lines = [stripped]
            started = True
            continue
        if started and stripped:
            current_lines.append(line.rstrip())
    if started and current_lines:
        entries.append((current_section, "\n".join(current_lines)))
    return entries


def _leading_preamble(text: str) -> str:
    lines = []
    for line in (text or "").split("\n"):
        stripped = line.strip()
        if _ENTRY_RE.match(stripped):
            break
        if stripped and not _SECTION_RE.match(stripped):
            lines.append(line.rstrip())
    return "\n".join(lines).strip()


def split_numbered_entries(text: str, metadata: dict | None = None, *,
                           chunk_size: int = 600,
                           chunk_overlap: int = 50) -> list[Document]:
    entries = _detect_entries(text)
    if not entries:
        return []
    base = dict(metadata or {})
    size = max(1, int(chunk_size))
    overlap = min(max(0, int(chunk_overlap)), size - 1)
    preamble = _leading_preamble(text)
    docs: list[Document] = []
    for index, (section, entry_text) in enumerate(entries):
        content = "%s\n%s" % (section, entry_text) if section else entry_text
        if index == 0 and preamble:
            content = preamble + "\n" + content
        if len(content) <= size:
            docs.append(Document(page_content=content, metadata=dict(base)))
            continue
        for chunk in split_text(content, chunk_size=size,
                                chunk_overlap=overlap):
            docs.append(Document(page_content=chunk, metadata=dict(base)))
    return docs


def _hard_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    step = max(1, chunk_size - chunk_overlap)
    return [text[i:i + chunk_size] for i in range(0, len(text), step)]


def _merge_pieces(pieces: list[str], sep: str, chunk_size: int,
                  chunk_overlap: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for piece in pieces:
        if not piece:
            continue
        candidate = (cur + sep + piece) if cur else piece
        if len(candidate) <= chunk_size:
            cur = candidate
            continue
        if cur:
            out.append(cur)
            tail = cur[-chunk_overlap:] if chunk_overlap > 0 else ""
            cur = (tail + sep + piece) if tail else piece
        else:
            cur = piece
        if len(cur) > chunk_size:
            out.extend(_hard_split(cur, chunk_size, chunk_overlap))
            cur = ""
    if cur:
        out.append(cur)
    return [item for item in out if item.strip()]


def _split(text: str, separators: list[str], chunk_size: int,
           chunk_overlap: int) -> list[str]:
    if not text or not text.strip():
        return []
    if len(text) <= chunk_size or not separators:
        return _hard_split(text, chunk_size, chunk_overlap)
    sep = separators[0]
    rest = separators[1:]
    if not sep or sep not in text:
        return _split(text, rest, chunk_size, chunk_overlap)
    pieces: list[str] = []
    for part in text.split(sep):
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append(part)
        else:
            pieces.extend(_split(part, rest, chunk_size, chunk_overlap))
    return _merge_pieces(pieces, sep, chunk_size, chunk_overlap)


def split_text(text: str, *, chunk_size: int = 600, chunk_overlap: int = 50,
               separators: list[str] | None = None) -> list[str]:
    seps = list(separators) if separators is not None else list(_DEFAULT_SEPARATORS)
    size = max(1, int(chunk_size))
    overlap = min(max(0, int(chunk_overlap)), size - 1)
    return _split(text, seps, size, overlap)


def split_document_text(text: str, metadata: dict | None = None, *,
                        chunk_size: int = 600, chunk_overlap: int = 50,
                        separators: list[str] | None = None) -> list[Document]:
    entries = split_numbered_entries(
        text, metadata, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if entries:
        return entries
    base = dict(metadata or {})
    return [
        Document(page_content=chunk, metadata=dict(base))
        for chunk in split_text(text, chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap, separators=separators)
    ]
