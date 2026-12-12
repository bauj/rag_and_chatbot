"""
Shared ChromaDB corpus loading and chunk-joining utilities.

Loads all (id, document, metadata) rows from a Chroma collection once using
paginated reads (avoiding SQLite's variable-count limit on large corpora) and
sorts by Chroma id to preserve deterministic ordering for BM25 tie-breaks.
"""

from typing import Any, Dict, List, Tuple


def load_corpus_rows(vectorstore: Any, batch_size: int = 5000) -> List[dict]:
    """
    Read all chunks from a Chroma vectorstore (or raw Chroma collection) in
    paginated batches and return canonical row dicts sorted by Chroma id.
    """
    if vectorstore is None:
        return []

    collection = getattr(vectorstore, "_collection", vectorstore)
    count_fn = getattr(collection, "count", None)
    get_fn = getattr(collection, "get", None)
    if not callable(count_fn) or not callable(get_fn):
        return []

    total = count_fn()
    if not isinstance(total, int) or total <= 0:
        return []

    records: List[Tuple[str, str, Dict[str, Any]]] = []
    for offset in range(0, total, batch_size):
        part = get_fn(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        ids = part.get("ids") or []
        docs = part.get("documents") or []
        metas = part.get("metadatas") or []
        for cid, doc, meta in zip(ids, docs, metas):
            records.append((cid, doc or "", meta or {}))

    records.sort(key=lambda r: r[0])

    rows: List[dict] = []
    for _cid, doc, meta in records:
        rows.append({
            "content": doc,
            "title": meta.get("title", ""),
            "url": meta.get("url", ""),
            "doc_type": meta.get("doc_type", ""),
            "hierarchy": meta.get("hierarchy", ""),
            "chunk_id": meta.get("chunk_id", 0),
            "module": meta.get("module", ""),
            "doc_category": meta.get("doc_category", ""),
            "metadata": {
                "parent_doc_id": meta.get("parent_doc_id", ""),
                "chunk_position": meta.get("chunk_position", ""),
                "quality_score": meta.get("quality_score", 0.0),
                "has_code": meta.get("has_code", False),
                "section_id": meta.get("section_id", ""),
            },
        })
    return rows


def join_chunks_text(fragments: List[dict], max_overlap: int = 500) -> str:
    """
    Join ordered chunk dicts into one continuous text string, stripping
    repeated `f"{title}\\n\\n"` headers and suffix/prefix chunker overlaps.
    """
    if not fragments:
        return ""

    text = fragments[0].get("content", "")
    for row in fragments[1:]:
        piece = row.get("content", "")
        title = row.get("title", "")
        header = f"{title}\n\n"
        if title and piece.startswith(header):
            piece = piece[len(header):]

        window = min(len(text), len(piece), max_overlap)
        overlap = 0
        for size in range(window, 0, -1):
            if text.endswith(piece[:size]):
                overlap = size
                break
        text += piece[overlap:]

    return text.strip()


def join_page_chunks(chunks: List[dict], max_overlap: int = 500) -> str:
    """
    Reconstruct a full page from its ordered chunks.

    Consecutive chunks sharing a non-empty `section_id` are joined via
    `join_chunks_text` (stripping repeated titles and chunker overlap);
    distinct sections are separated with a blank line (`\\n\\n`). When chunks
    carry no `section_id`, falls back to `join_chunks_text` across the run.
    """
    if not chunks:
        return ""

    groups: List[List[dict]] = []
    for chunk in chunks:
        sid = chunk.get("metadata", {}).get("section_id", "")
        if groups:
            prev_sid = groups[-1][0].get("metadata", {}).get("section_id", "")
            if sid == prev_sid:
                groups[-1].append(chunk)
                continue
        groups.append([chunk])

    parts = [join_chunks_text(group, max_overlap=max_overlap) for group in groups]
    return "\n\n".join(p for p in parts if p).strip()


def _normalize_page_url(url: str) -> str:
    return url.split("#", 1)[0].split("?", 1)[0]


def _chunk_sort_key(row: dict) -> tuple:
    """
    Sort chunks of a page in reading order: `chunk_id` is per-page sequential,
    while `chunk_position` ("1/N") is per-section — so `chunk_id` MUST be the
    primary key and `chunk_position` the secondary tie-break.
    """
    chunk_id = row.get("chunk_id")
    try:
        chunk_id_int = int(chunk_id)
    except (TypeError, ValueError):
        chunk_id_int = None

    pos = row.get("metadata", {}).get("chunk_position", "")
    numerator = None
    if isinstance(pos, str) and "/" in pos:
        head = pos.split("/", 1)[0].strip()
        if head.isdigit():
            numerator = int(head)

    return (
        chunk_id_int if chunk_id_int is not None else float("inf"),
        numerator if numerator is not None else float("inf"),
    )


def build_page_catalog(corpus_rows: List[dict]) -> Tuple[List[dict], Dict[str, List[dict]]]:
    """
    Derive the page catalog and per-page ordered chunk map directly from
    ChromaDB corpus rows (replaces page_index.json).

    Returns (page_index, chunks_by_url):
      - page_index: list of {url, filename, qualified_name, title, module, doc_category}
      - chunks_by_url: {page_url: [row, ...]} sorted by (chunk_position, chunk_id)
    """
    chunks_by_url: Dict[str, List[dict]] = {}
    for row in corpus_rows:
        raw_url = row.get("url") or row.get("metadata", {}).get("parent_doc_id") or ""
        page_url = _normalize_page_url(raw_url)
        if not page_url:
            continue
        chunks_by_url.setdefault(page_url, []).append(row)

    page_index: List[dict] = []
    for page_url, chunks in chunks_by_url.items():
        chunks.sort(key=_chunk_sort_key)
        first = chunks[0]
        parts = [p for p in page_url.split("/") if p]
        filename = parts[-1] if parts else page_url
        qualified_name = "/".join(parts[-2:]) if len(parts) >= 2 else filename
        page_index.append({
            "url": page_url,
            "filename": filename,
            "qualified_name": qualified_name,
            "title": first.get("title", ""),
            "module": first.get("module", ""),
            "doc_category": first.get("doc_category", ""),
        })

    return page_index, chunks_by_url
